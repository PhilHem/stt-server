package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/google/uuid"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"

	"github.com/PhilHem/stt-server/internal/audio"
	"github.com/PhilHem/stt-server/internal/config"
	"github.com/PhilHem/stt-server/internal/observe"
	"github.com/PhilHem/stt-server/internal/recognizer"
)

const requestIDHeader = "X-Request-ID"

// parseSpeakerCount extracts a "speakers=N" hint from the transcription prompt
// field — the standard OpenAI field LiteLLM forwards, used to carry the speaker
// count past the proxy. Returns 0 when absent or unparseable.
func parseSpeakerCount(prompt string) int {
	const key = "speakers="
	i := strings.Index(prompt, key)
	if i < 0 {
		return 0
	}
	rest := prompt[i+len(key):]
	j := 0
	for j < len(rest) && rest[j] >= '0' && rest[j] <= '9' {
		j++
	}
	if j == 0 {
		return 0
	}
	n, _ := strconv.Atoi(rest[:j])
	return n
}

// validLangs is the set of ISO 639-1 codes supported by Parakeet V3.
var validLangs = map[string]bool{
	"bg": true, "hr": true, "cs": true, "da": true, "nl": true,
	"en": true, "et": true, "fi": true, "fr": true, "de": true,
	"el": true, "hu": true, "it": true, "lv": true, "lt": true,
	"mt": true, "pl": true, "pt": true, "ro": true, "ru": true,
	"sk": true, "sl": true, "es": true, "sv": true, "uk": true,
	"unknown": true,
}

func sanitizeLang(lang string) string {
	if validLangs[lang] {
		return lang
	}
	return "other"
}

var tracer = otel.Tracer("stt-server")

func handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{
		"status":  "ok",
		"version": config.Version,
	})
}

func handleReady(pool *recognizer.Pool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if pool == nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			json.NewEncoder(w).Encode(map[string]string{"status": "not ready", "reason": "recognizer not initialized"})
			return
		}
		if err := pool.Ping(r.Context()); err != nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			json.NewEncoder(w).Encode(map[string]string{"status": "not ready", "reason": err.Error()})
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]string{
			"status":  "ready",
			"version": config.Version,
		})
	}
}

func handleModels(cfg config.Config) http.HandlerFunc {
	resp := map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id":       filepath.Base(cfg.ModelDir),
			"object":   "model",
			"owned_by": "local",
		}},
	}
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(resp)
	}
}

func handleTranscription(pool *recognizer.Pool, cfg config.Config, m *observe.Metrics, sem chan struct{}, queue chan struct{}, maxBodyBytes int64) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Request timeout — applies to queue wait + processing
		ctx, cancel := context.WithTimeout(r.Context(), cfg.RequestTimeout)
		defer cancel()

		// Try to get a processing slot immediately
		select {
		case sem <- struct{}{}:
			defer func() { <-sem }()
		default:
			// All slots busy — try to enter the queue
			select {
			case queue <- struct{}{}:
				// In queue — wait for a slot
				m.RequestsQueued.Inc()
				select {
				case sem <- struct{}{}:
					<-queue // leave queue, enter processing
					m.RequestsQueued.Dec()
					defer func() { <-sem }()
				case <-ctx.Done():
					<-queue
					m.RequestsQueued.Dec()
					m.RequestsTotal.WithLabelValues("408", "").Inc()
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusRequestTimeout)
					json.NewEncoder(w).Encode(map[string]any{
						"error": map[string]any{
							"message": "request timed out while queued",
							"type":    "server_error",
							"code":    "408",
						},
					})
					return
				}
			default:
				// Queue full — reject with 429 + Retry-After
				m.RequestsTotal.WithLabelValues("429", "").Inc()
				w.Header().Set("Retry-After", "5")
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusTooManyRequests)
				json.NewEncoder(w).Encode(map[string]any{
					"error": map[string]any{
						"message": fmt.Sprintf("server busy: %d requests processing, %d queued", cfg.MaxConcurrent, cfg.MaxQueue),
						"type":    "rate_limit_error",
						"code":    "429",
					},
				})
				return
			}
		}

		// Extract W3C traceparent from upstream, or start a new trace
		ctx = otel.GetTextMapPropagator().Extract(ctx, propagatorCarrier(r.Header))
		ctx, span := tracer.Start(ctx, "transcribe",
			trace.WithSpanKind(trace.SpanKindServer),
		)
		defer span.End()

		start := time.Now()
		m.RequestsInProgress.Inc()
		defer m.RequestsInProgress.Dec()

		// Propagate or generate request ID
		reqID := r.Header.Get(requestIDHeader)
		if reqID == "" {
			reqID = r.Header.Get("X-Litellm-Call-Id")
		}
		if reqID == "" {
			reqID = uuid.NewString()
		}
		reqID = sanitizeRequestID(reqID)
		w.Header().Set(requestIDHeader, reqID)
		span.SetAttributes(attribute.String("request.id", reqID))

		// Inject trace context into response
		otel.GetTextMapPropagator().Inject(ctx, propagatorCarrier(w.Header()))

		// Limit request body size
		r.Body = http.MaxBytesReader(w, r.Body, maxBodyBytes)

		// Parse multipart form
		if err := r.ParseMultipartForm(maxBodyBytes); err != nil {
			m.RequestsTotal.WithLabelValues("400", "").Inc()
			span.SetStatus(codes.Error, "invalid multipart form")
			slog.Debug("multipart parse failed", "error", err)
			msg := "invalid request body"
			if err.Error() == "http: request body too large" || strings.Contains(err.Error(), "too large") {
				msg = fmt.Sprintf("file size exceeds maximum of %d MB", cfg.MaxFileSizeMB)
			}
			httpError(w, r, ctx, reqID, http.StatusBadRequest, observe.TraceAttrs, "%s", msg)
			return
		}
		if r.MultipartForm != nil {
			defer r.MultipartForm.RemoveAll()
		}

		file, header, err := r.FormFile("file")
		if err != nil {
			m.RequestsTotal.WithLabelValues("400", "").Inc()
			span.SetStatus(codes.Error, "missing file field")
			httpError(w, r, ctx, reqID, http.StatusBadRequest, observe.TraceAttrs, "missing 'file' field")
			return
		}
		defer file.Close()

		audioData, err := io.ReadAll(file)
		if err != nil {
			m.RequestsTotal.WithLabelValues("400", "").Inc()
			span.SetStatus(codes.Error, "read file failed")
			slog.Debug("file read failed", "error", err)
			httpError(w, r, ctx, reqID, http.StatusBadRequest, observe.TraceAttrs, "file too large or unreadable")
			return
		}

		safeFilename := sanitizeRequestID(header.Filename) // reuse same sanitizer
		span.SetAttributes(
			attribute.String("audio.filename", safeFilename),
			attribute.Int("audio.size_bytes", len(audioData)),
		)

		// Convert to 16kHz mono PCM via ffmpeg
		_, decodeSpan := tracer.Start(ctx, "audio.decode")
		decodeStart := time.Now()
		maxSamples := int(cfg.MaxAudioDuration.Seconds()) * audio.TargetSampleRate
		samples, sampleRate, err := audio.Decode(ctx, audioData, header.Filename, maxSamples)
		decodeElapsed := time.Since(decodeStart)
		decodeSpan.End()

		if err != nil {
			m.RequestsTotal.WithLabelValues("400", "").Inc()
			span.SetStatus(codes.Error, "audio decode failed")
			httpError(w, r, ctx, reqID, http.StatusBadRequest, observe.TraceAttrs, "audio decode failed: %v", err)
			return
		}
		m.DecodeDuration.Observe(decodeElapsed.Seconds())

		// Enforce min audio duration — sherpa-onnx crashes on < ~80 samples (5ms).
		// Use 100ms (1600 samples at 16kHz) as a safe minimum.
		const minSamples = 1600
		if len(samples) < minSamples {
			m.RequestsTotal.WithLabelValues("400", "").Inc()
			span.SetStatus(codes.Error, "audio too short")
			httpError(w, r, ctx, reqID, http.StatusBadRequest, observe.TraceAttrs,
				"audio too short (minimum 100ms required)")
			return
		}

		// Enforce max audio duration
		audioDur := float32(len(samples)) / float32(sampleRate)
		if audioDur > float32(cfg.MaxAudioDuration.Seconds()) {
			m.RequestsTotal.WithLabelValues("413", "").Inc()
			span.SetStatus(codes.Error, "audio too long")
			httpError(w, r, ctx, reqID, http.StatusRequestEntityTooLarge, observe.TraceAttrs,
				"audio duration %.0fs exceeds limit of %ds", audioDur, int(cfg.MaxAudioDuration.Seconds()))
			return
		}

		// Diarization is opt-in per request via the model name (the only field
		// that survives the LiteLLM proxy): the diarize model alias triggers it.
		// A speaker-count hint rides in the standard "prompt" field (also
		// forwarded by LiteLLM) as "speakers=N"; a count of 1..4 routes to the
		// fast diarizer (Sortformer), otherwise pyannote handles any count.
		diar := recognizer.DiarizeOptions{
			Enabled:      cfg.DiarizeModel != "" && r.FormValue("model") == cfg.DiarizeModel,
			SpeakerCount: parseSpeakerCount(r.FormValue("prompt")),
		}

		// Inference
		_, inferSpan := tracer.Start(ctx, "model.inference")
		result, err := pool.Transcribe(ctx, samples, sampleRate, diar)
		inferSpan.End()

		if err != nil {
			code, message := http.StatusInternalServerError, "transcription failed"
			if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) || ctx.Err() != nil {
				code, message = http.StatusRequestTimeout, "transcription timed out"
			}
			m.RequestsTotal.WithLabelValues(strconv.Itoa(code), "").Inc()
			span.SetStatus(codes.Error, message)
			httpError(w, r, ctx, reqID, code, observe.TraceAttrs, "%s", message)
			return
		}

		elapsed := time.Since(start)

		// Language: prefer model detection, fall back to client hint.
		// Raw lang is used in the API response; sanitized lang is used for
		// metrics, logs, and spans to prevent cardinality bombs and log injection.
		rawLang := result.Language
		if rawLang == "" {
			if hint := r.FormValue("language"); hint != "" {
				rawLang = hint
			} else {
				rawLang = "unknown"
			}
		}
		lang := sanitizeLang(rawLang)

		span.SetAttributes(
			attribute.Float64("audio.duration_s", float64(result.Duration)),
			attribute.Int64("elapsed_ms", elapsed.Milliseconds()),
			attribute.Int64("inference_ms", result.InferenceTime.Milliseconds()),
			attribute.Int64("decode_ms", decodeElapsed.Milliseconds()),
			attribute.String("lang", lang),
		)
		span.SetStatus(codes.Ok, "")

		// Record metrics
		m.RequestsTotal.WithLabelValues("200", lang).Inc()
		m.RequestDuration.Observe(elapsed.Seconds())
		m.InferenceDuration.Observe(result.InferenceTime.Seconds())
		m.AudioDuration.Observe(float64(result.Duration))
		m.AudioBytesTotal.Add(float64(len(audioData)))

		// Log with trace context
		logAttrs := append([]any{
			"request_id", reqID,
			"file", safeFilename,
			"size_bytes", len(audioData),
			"duration_s", fmt.Sprintf("%.1f", result.Duration),
			"elapsed_ms", elapsed.Milliseconds(),
			"decode_ms", decodeElapsed.Milliseconds(),
			"inference_ms", result.InferenceTime.Milliseconds(),
			"lang", lang,
		}, observe.TraceAttrs(ctx)...)
		slog.Info("transcribed", logAttrs...)

		// Build word and segment timing data from tokens/timestamps
		var words []Word
		var segments []Segment
		if len(result.Tokens) > 0 && len(result.Timestamps) > 0 {
			starts, ends := tokenTimesToStartEnd(result.Timestamps)
			words = buildWords(result.Tokens, starts, ends)
			segments = buildSegments(words)
		}

		// When diarization ran, fold the speaker labels into the text itself.
		// The LiteLLM proxy in front of this server only forwards the "text"
		// field, so a separate structured "speakers" array would not reach the
		// caller — labelled text does.
		speakers := speakerTurns(result.Segments)
		displayText := result.Text
		if len(speakers) > 0 {
			displayText = formatSpeakers(speakers, cfg.SpeakerLabel)
		}

		// Response format (OpenAI-compatible)
		responseFormat := r.FormValue("response_format")
		switch responseFormat {
		case "text":
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			fmt.Fprint(w, displayText)
		case "verbose_json":
			w.Header().Set("Content-Type", "application/json")
			resp := map[string]any{
				"task":     "transcribe",
				"text":     displayText,
				"language": rawLang,
				"duration": result.Duration,
			}
			if len(words) > 0 {
				resp["words"] = words
				resp["segments"] = segments
			}
			if len(speakers) > 0 {
				resp["speakers"] = speakers
			}
			json.NewEncoder(w).Encode(resp)
		case "srt":
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			fmt.Fprint(w, formatSRT(segments))
		case "vtt":
			w.Header().Set("Content-Type", "text/vtt; charset=utf-8")
			fmt.Fprint(w, formatVTT(segments))
		default:
			w.Header().Set("Content-Type", "application/json")
			resp := map[string]any{"text": displayText}
			if len(speakers) > 0 {
				resp["speakers"] = speakers
			}
			json.NewEncoder(w).Encode(resp)
		}
	}
}
