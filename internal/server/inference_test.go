package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"strconv"
	"strings"
	"testing"

	"github.com/PhilHem/stt-server/internal/recognizer"
)

type failingEngine struct{ err error }

func (e *failingEngine) ModelType() string { return "test" }
func (e *failingEngine) Close()            {}
func (e *failingEngine) Transcribe(context.Context, []float32, int, recognizer.DiarizeOptions) (*recognizer.TranscriptionResult, error) {
	if e.err != nil {
		err := e.err
		e.err = nil
		return nil, err
	}
	return &recognizer.TranscriptionResult{Text: "recovered"}, nil
}

func TestInferenceErrorAndRecovery(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("requires ffmpeg")
	}
	wav := silentWAV()
	for _, tc := range []struct {
		name string
		err  error
		code int
	}{
		{"worker exit", errors.New("private worker detail"), http.StatusInternalServerError},
		{"deadline", fmt.Errorf("private worker detail: %w", context.DeadlineExceeded), http.StatusRequestTimeout},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pool, err := recognizer.NewPool(func(recognizer.Config) (recognizer.Engine, error) { return &failingEngine{err: tc.err}, nil }, recognizer.Config{}, 1)
			if err != nil {
				t.Fatal(err)
			}
			defer pool.Close()
			handler := New(pool, testCfg, testMetrics).Handler
			submit := func() *httptest.ResponseRecorder {
				w := httptest.NewRecorder()
				handler.ServeHTTP(w, newMultipartRequest(t, "/v1/audio/transcriptions", "file", "speech.wav", wav))
				return w
			}
			w := submit()
			var response struct {
				Error struct{ Code, Message, Type string }
			}
			if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil {
				t.Fatal(err)
			}
			if w.Code != tc.code || response.Error.Code != strconv.Itoa(tc.code) || strings.Contains(w.Body.String(), "private worker detail") {
				t.Fatalf("unexpected error %d: %s", w.Code, w.Body)
			}
			if tc.code == 500 && (response.Error.Type != "server_error" || strings.Contains(response.Error.Message, "timed out")) {
				t.Fatal(w.Body.String())
			}
			if next := submit(); next.Code != http.StatusOK || !strings.Contains(next.Body.String(), "recovered") {
				t.Fatalf("next request: %d %s", next.Code, next.Body)
			}
		})
	}
}

type diarizationProbe struct {
	failingEngine
	enabled bool
}

func (e *diarizationProbe) Transcribe(_ context.Context, _ []float32, _ int, d recognizer.DiarizeOptions) (*recognizer.TranscriptionResult, error) {
	e.enabled = d.Enabled
	return &recognizer.TranscriptionResult{Text: "test"}, nil
}

func TestDiarizationUsesModelAliasOnly(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("requires ffmpeg")
	}
	cfg := testCfg
	cfg.DiarizeModel = "parakeet-v3-diarize"
	probe := &diarizationProbe{}
	pool, err := recognizer.NewPool(func(recognizer.Config) (recognizer.Engine, error) { return probe, nil }, recognizer.Config{}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	handler := New(pool, cfg, testMetrics).Handler
	for _, tc := range []struct {
		model, prompt string
		want          bool
	}{
		{cfg.DiarizeModel, "", true},
		{cfg.DiarizeModel, "speakers=2", true},
		{"parakeet-v3", "speakers=2", false},
	} {
		req := newMultipartRequestWithFields(t, "/v1/audio/transcriptions", "file", "speech.wav", silentWAV(), map[string]string{"model": tc.model, "prompt": tc.prompt})
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, req)
		if w.Code != http.StatusOK || probe.enabled != tc.want {
			t.Fatalf("%+v: status %d, diarization %v", tc, w.Code, probe.enabled)
		}
	}
}

func silentWAV() []byte {
	// 200 ms of 16 kHz, mono PCM16. The runtime ffmpeg has no lavfi source.
	return append([]byte("RIFF\x24\x19\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"+
		"\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x19\x00\x00"), make([]byte, 6400)...)
}
