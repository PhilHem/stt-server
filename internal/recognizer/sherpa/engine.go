package sherpa

import (
	"context"
	"fmt"
	"log/slog"
	"math"
	"strings"
	"time"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"

	"github.com/PhilHem/stt-server/internal/recognizer"
)

// Engine owns the native recognizer in a worker. ServeWorker serializes
// calls. The parent enforces the request deadline outside the native code.
type Engine struct {
	inner     *sherpa.OfflineRecognizer
	vad       *sherpa.VoiceActivityDetector // nil unless a VAD model is configured
	diar      *httpDiarizer                 // nil unless a diarization service is configured
	fastDiar  *httpDiarizer                 // nil unless a fast (Sortformer) service is configured
	fastMax   float64                       // max audio seconds for the fast diarizer (0 = no cap)
	modelType string
	budget    *Budget // per-worker batch estimate; nil = unbounded
}

// New creates a sherpa-onnx Engine from the given configuration.
func New(cfg recognizer.Config) (recognizer.Engine, error) {
	config := sherpa.OfflineRecognizerConfig{}
	config.FeatConfig.SampleRate = 16000
	config.FeatConfig.FeatureDim = 80
	config.DecodingMethod = "greedy_search"
	config.ModelConfig.NumThreads = cfg.NumThreads
	config.ModelConfig.Provider = cfg.Provider

	// Auto-detect model type from files present in the directory
	modelType, err := detectModel(&config, cfg.ModelDir, cfg.Language)
	if err != nil {
		return nil, err
	}

	r := sherpa.NewOfflineRecognizer(&config)
	if r == nil {
		return nil, fmt.Errorf("sherpa-onnx failed to create recognizer (check model files)")
	}

	eng := &Engine{inner: r, modelType: modelType, budget: workerBudget()}

	// Optional voice-activity detector: when present, long audio is split on
	// real speech boundaries instead of by fixed windows.
	if cfg.VadModel != "" {
		vad := newVAD(cfg.VadModel)
		if vad == nil {
			sherpa.DeleteOfflineRecognizer(r)
			return nil, fmt.Errorf("failed to create VAD from %s", cfg.VadModel)
		}
		eng.vad = vad
		slog.Info("VAD segmentation enabled", "model", cfg.VadModel)
	}

	// Optional speaker diarization via an external GPU service. When configured,
	// a request can opt in (see Transcribe's diar options). The general-purpose
	// diarizer (pyannote) handles arbitrary speaker counts; the fast diarizer
	// (Sortformer) is used when the caller hints 1..4 speakers.
	if cfg.DiarizeURL != "" {
		eng.diar = newHTTPDiarizer(cfg.DiarizeURL)
		slog.Info("speaker diarization available", "url", cfg.DiarizeURL)
	}
	if cfg.FastDiarizeURL != "" {
		eng.fastDiar = newHTTPDiarizer(cfg.FastDiarizeURL)
		eng.fastMax = float64(cfg.FastDiarizeMaxSeconds)
		slog.Info("fast speaker diarization available", "url", cfg.FastDiarizeURL, "max_seconds", cfg.FastDiarizeMaxSeconds)
	}

	return eng, nil
}

// Transcribe runs speech recognition on the given audio samples.
func (e *Engine) Transcribe(ctx context.Context, samples []float32, sampleRate int, diar recognizer.DiarizeOptions) (*recognizer.TranscriptionResult, error) {
	if len(samples) == 0 {
		return &recognizer.TranscriptionResult{Duration: 0}, nil
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Long audio is segmented before recognition; the offline recognizer
	// crashes on a single very long utterance. Diarization (when configured)
	// splits on per-speaker turns and tags each segment with its speaker; a
	// VAD splits on speech boundaries; otherwise we fall back to fixed
	// windows cut at the quietest point. Segments are then decoded in
	// batches so the encoder runs on the GPU with full occupancy.
	var segs []segment
	diarized := false
	durationSec := float64(len(samples)) / float64(sampleRate)
	if diarizer := e.pickDiarizer(diar, durationSec); diarizer != nil {
		ds, err := diarizer.segments(ctx, samples, sampleRate)
		// The fast diarizer (Sortformer) can OOM on long audio; rather than
		// drop straight to an unlabelled transcript, retry with the
		// general-purpose diarizer (pyannote) which has bounded memory.
		if err != nil && diarizer == e.fastDiar && e.diar != nil {
			slog.Warn("fast diarization failed; retrying with general-purpose diarizer", "error", err)
			ds, err = e.diar.segments(ctx, samples, sampleRate)
		}
		if err != nil {
			// Don't fail the whole request on a diarization hiccup — fall back
			// to a plain transcript without speaker labels.
			slog.Warn("diarization failed; transcribing without speakers", "error", err)
		} else {
			segs = ds
			diarized = true
		}
	}
	switch {
	case diarized:
		// segs already built (per-speaker turns)
	case e.vad != nil:
		segs = segmentByVAD(e.vad, samples)
		for i := range segs {
			segs[i].speaker = -1
		}
	default:
		// Pre-cap the window so a single stream never exceeds the VRAM budget
		// (no-op when unbounded). Long files just yield more, smaller windows.
		target := chunkTargetSeconds
		if e.budget != nil {
			if mw := int(math.Floor(e.budget.maxWindowSeconds())); mw >= 1 && mw < target {
				target = mw
			}
		}
		for _, w := range splitWindows(samples, sampleRate, target, chunkSearchSeconds) {
			segs = append(segs, segment{start: w.start, samples: samples[w.start:w.end], speaker: -1})
		}
	}

	// Sub-split any segment (e.g. a long diarized/VAD turn) that alone would
	// exceed the budget, so every decoded stream fits at batch size 1.
	segs = e.ensureFitsBudget(segs, sampleRate)

	res, err := e.decodeBatched(ctx, segs, sampleRate)
	if err != nil {
		return nil, err
	}
	res.Duration = float32(len(samples)) / float32(sampleRate)
	return res, nil
}

// pickDiarizer chooses the diarization backend for a request, or nil when
// diarization is not requested/available. A caller-supplied hint of 1..4
// speakers prefers the fast diarizer (Sortformer) — but only for audio short
// enough to fit its quadratic attention memory; longer recordings fall to the
// general-purpose diarizer (pyannote), which also handles arbitrary counts.
func (e *Engine) pickDiarizer(diar recognizer.DiarizeOptions, durationSec float64) *httpDiarizer {
	if !diar.Enabled {
		return nil
	}
	if diar.SpeakerCount >= 1 && diar.SpeakerCount <= 4 && e.fastDiar != nil &&
		(e.fastMax <= 0 || durationSec <= e.fastMax) {
		return e.fastDiar
	}
	return e.diar
}

// maxBatch applies only when no VRAM estimate is configured.
const maxBatch = 4

// grp is a half-open [i,j) range of segments decoded together.
type grp struct{ i, j int }

// planBatches groups segments into decode batches. Unbounded, it falls back to
// fixed maxBatch-sized groups (current behaviour). With a budget set it greedily
// grows each batch while the predicted cost (safety·max(floor, k·n·longestSec −
// base)) stays within budget and within the per-length batch limit — using
// the longest stream to account for padding.
func (e *Engine) planBatches(segs []segment, sampleRate int) []grp {
	var groups []grp
	if e.budget == nil {
		for _, b := range batchBounds(len(segs), maxBatch) {
			groups = append(groups, grp{i: b[0], j: b[1]})
		}
		return groups
	}
	secs := func(s segment) float64 { return float64(len(s.samples)) / float64(sampleRate) }
	i := 0
	for i < len(segs) {
		longest := 0.0
		j := i
		for j < len(segs) {
			cand := math.Max(longest, secs(segs[j]))
			n := j - i + 1
			if n > e.budget.maxBatchFor(cand) {
				break
			}
			if e.budget.cost(n, cand) > e.budget.budgetGB {
				break
			}
			longest = cand
			j++
		}
		if j == i { // always make progress; the window pre-cap guarantees 1 fits
			j = i + 1
		}
		groups = append(groups, grp{i: i, j: j})
		i = j
	}
	return groups
}

// ensureFitsBudget sub-splits any segment longer than the budget's max single
// stream so every decoded stream fits at batch size 1. No-op when unbounded; the
// default branch already pre-caps its own windows, so this mainly bounds long
// diarized/VAD turns.
func (e *Engine) ensureFitsBudget(segs []segment, sampleRate int) []segment {
	if e.budget == nil {
		return segs
	}
	maxWin := int(math.Floor(e.budget.maxWindowSeconds()))
	if maxWin < 1 {
		maxWin = 1
	}
	maxSamples := maxWin * sampleRate
	var out []segment
	for _, sg := range segs {
		if len(sg.samples) <= maxSamples {
			out = append(out, sg)
			continue
		}
		// Keep the full quiet-cut search inside the admission limit.
		search := min(chunkSearchSeconds, maxWin/3)
		for _, w := range splitWindows(sg.samples, sampleRate, maxWin-search, search) {
			out = append(out, segment{start: sg.start + w.start, samples: sg.samples[w.start:w.end], speaker: sg.speaker})
		}
	}
	return out
}

// decodeBatched decodes the segments in batches via DecodeStreams (the encoder
// runs once per batch on the GPU) and joins the results in chronological order.
// Per-segment token timestamps are shifted onto the original timeline.
func (e *Engine) decodeBatched(ctx context.Context, segs []segment, sampleRate int) (*recognizer.TranscriptionResult, error) {
	type decoded struct {
		speaker    int
		start, end float32
		text       string
	}
	var (
		texts      []string
		tokens     []string
		timestamps []float32
		results    []decoded
		lang       string
		inferTotal time.Duration
	)

	for _, g := range e.planBatches(segs, sampleRate) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		batch := segs[g.i:g.j]

		streams := make([]*sherpa.OfflineStream, len(batch))
		for i, sg := range batch {
			st := sherpa.NewOfflineStream(e.inner)
			st.AcceptWaveform(sampleRate, sg.samples)
			streams[i] = st
		}

		inferStart := time.Now()
		e.inner.DecodeStreams(streams)
		inferTotal += time.Since(inferStart)

		for i, st := range streams {
			out := st.GetResult()
			if out != nil {
				sg := batch[i]
				text := strings.TrimSpace(out.Text)
				if text != "" {
					texts = append(texts, text)
				}
				if lang == "" {
					lang = out.Lang
				}
				tokens = append(tokens, out.Tokens...)
				offset := float32(sg.start) / float32(sampleRate)
				for _, ts := range out.Timestamps {
					timestamps = append(timestamps, ts+offset)
				}
				results = append(results, decoded{
					speaker: sg.speaker,
					start:   offset,
					end:     float32(sg.start+len(sg.samples)) / float32(sampleRate),
					text:    text,
				})
			}
			sherpa.DeleteOfflineStream(st)
		}
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Merge consecutive same-speaker segments into turns. Only when diarization
	// ran (speaker >= 0); otherwise there are no per-speaker turns to report.
	var turns []recognizer.SpeakerTurn
	for _, d := range results {
		if d.speaker < 0 || d.text == "" {
			continue
		}
		if n := len(turns); n > 0 && turns[n-1].Speaker == d.speaker {
			turns[n-1].Text += " " + d.text
			turns[n-1].End = d.end
		} else {
			turns = append(turns, recognizer.SpeakerTurn{
				Speaker: d.speaker, Start: d.start, End: d.end, Text: d.text,
			})
		}
	}

	return &recognizer.TranscriptionResult{
		Text:          strings.Join(texts, " "),
		Language:      lang,
		InferenceTime: inferTotal,
		Tokens:        tokens,
		Timestamps:    timestamps,
		Segments:      turns,
	}, nil
}

// Close runs after ServeWorker has finished its last synchronous decode.
func (e *Engine) Close() {
	sherpa.DeleteOfflineRecognizer(e.inner)
	if e.vad != nil {
		sherpa.DeleteVoiceActivityDetector(e.vad)
	}
}

// ModelType returns the detected model type.
func (e *Engine) ModelType() string {
	return e.modelType
}
