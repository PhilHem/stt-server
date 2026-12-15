//go:build unix

package recognizer

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestMain doubles as the worker child: the tests re-run this test binary with
// STT_TEST_WORKER=1, so the fake engine crashes or hangs in a real process.
func TestMain(m *testing.M) {
	if os.Getenv("STT_TEST_WORKER") == "1" {
		if err := ServeWorker(os.NewFile(3, "in"), os.NewFile(4, "out"), newFakeEngine); err != nil {
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

const (
	abortSample = 1 // aborts the child like an uncaught Ort::Exception
	hangSample  = 2 // never returns
	errorSample = 3 // returns an engine error
)

type fakeEngine struct{}

func newFakeEngine(cfg Config) (Engine, error) {
	if cfg.ModelDir == "hang" {
		time.Sleep(time.Hour)
	}
	if cfg.ModelDir == "missing" {
		return nil, errors.New("no model in missing")
	}
	return fakeEngine{}, nil
}

func (fakeEngine) Transcribe(_ context.Context, samples []float32, sampleRate int, _ DiarizeOptions) (*TranscriptionResult, error) {
	switch samples[0] {
	case abortSample:
		_ = syscall.Kill(os.Getpid(), syscall.SIGABRT)
		time.Sleep(time.Hour)
	case hangSample:
		time.Sleep(time.Hour)
	case errorSample:
		return nil, errors.New("engine error")
	}
	return &TranscriptionResult{
		Text:       fmt.Sprintf("pid=%d %s", os.Getpid(), digest(samples)),
		Duration:   float32(len(samples)) / float32(sampleRate),
		Tokens:     []string{"a", "\xff"}, // byte-level tokens need not be valid UTF-8
		Timestamps: []float32{0.1, 1.25},
		Segments:   []SpeakerTurn{{Speaker: 1, Start: 0.1, End: 1.25, Text: "a"}},
	}, nil
}

func (fakeEngine) Close()            {}
func (fakeEngine) ModelType() string { return "fake" }

func digest(samples []float32) string {
	var sum float64
	for _, s := range samples {
		sum += float64(s)
	}
	return fmt.Sprintf("n=%d sum=%g", len(samples), sum)
}

func testWorkerCmd() *exec.Cmd {
	cmd := exec.Command(os.Args[0], "-test.run=^$")
	cmd.Env = append(os.Environ(), "STT_TEST_WORKER=1", "GOTRACEBACK=none")
	return cmd
}

func newTestWorker(t *testing.T) *Worker {
	t.Helper()
	eng, err := NewWorker(testWorkerCmd, Config{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(eng.Close)
	return eng.(*Worker)
}

func speech(n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(i%1000)/1000 - 0.5
	}
	return s
}

// childPID reports the worker's current child; it waits for a running restart.
func childPID(t *testing.T, w *Worker) int {
	t.Helper()
	w.sem <- struct{}{}
	defer func() { <-w.sem }()
	if w.child == nil {
		t.Fatal("no running child")
	}
	return w.child.cmd.Process.Pid
}

func isContextErr(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

func TestWorkerRoundTrip(t *testing.T) {
	w := newTestWorker(t)
	if w.ModelType() != "fake" {
		t.Fatalf("model type %q", w.ModelType())
	}
	samples := speech(1 << 20) // far beyond the pipe buffer
	res, err := w.Transcribe(context.Background(), samples, 16000, DiarizeOptions{Enabled: true, SpeakerCount: 2})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(res.Text, digest(samples)) {
		t.Fatalf("samples changed in transit: %q, want %q", res.Text, digest(samples))
	}
	want := &TranscriptionResult{
		Text:       res.Text,
		Duration:   float32(len(samples)) / 16000,
		Tokens:     []string{"a", "\xff"},
		Timestamps: []float32{0.1, 1.25},
		Segments:   []SpeakerTurn{{Speaker: 1, Start: 0.1, End: 1.25, Text: "a"}},
	}
	if !reflect.DeepEqual(res, want) {
		t.Fatalf("got %+v, want %+v", res, want)
	}

	pid := childPID(t, w)
	if _, err := w.Transcribe(context.Background(), []float32{errorSample}, 16000, DiarizeOptions{}); err == nil || err.Error() != "engine error" {
		t.Fatalf("engine error not passed through: %v", err)
	}
	if childPID(t, w) != pid {
		t.Fatal("an engine error must not restart the child")
	}
}

func TestWorkerAbortFailsOneRequestAndRecovers(t *testing.T) {
	pool, err := NewPool(func(cfg Config) (Engine, error) { return NewWorker(testWorkerCmd, cfg) }, Config{}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	ctx := context.Background()

	before, err := pool.Transcribe(ctx, speech(1600), 16000, DiarizeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	_, err = pool.Transcribe(ctx, []float32{abortSample}, 16000, DiarizeOptions{})
	if err == nil || isContextErr(err) {
		t.Fatalf("want a non-context error after the child aborted, got %v", err)
	}
	after, err := pool.Transcribe(ctx, speech(1600), 16000, DiarizeOptions{})
	if err != nil {
		t.Fatalf("next transcription after abort: %v", err)
	}
	if after.Text == before.Text {
		t.Fatalf("expected a new child process, both replies came from %q", after.Text)
	}
}

func TestWorkerCancelKillsChildAndRecovers(t *testing.T) {
	w := newTestWorker(t)
	pid := childPID(t, w)

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err := w.Transcribe(ctx, []float32{hangSample}, 16000, DiarizeOptions{})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("want deadline error, got %v", err)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Fatalf("cancel took %v", d)
	}
	if err := syscall.Kill(pid, 0); !errors.Is(err, syscall.ESRCH) {
		t.Fatalf("hung child %d still exists: %v", pid, err)
	}

	if _, err := w.Transcribe(context.Background(), speech(1600), 16000, DiarizeOptions{}); err != nil {
		t.Fatalf("next transcription after cancel: %v", err)
	}
	if childPID(t, w) == pid {
		t.Fatal("expected a new child process")
	}
}

func TestWorkerReplacesChildThatDiedWhileIdle(t *testing.T) {
	w := newTestWorker(t)
	c := w.child
	_ = c.cmd.Process.Kill() // like the OOM killer
	<-c.exited

	if _, err := w.Transcribe(context.Background(), speech(1600), 16000, DiarizeOptions{}); err != nil {
		t.Fatalf("request after idle death: %v", err)
	}
	if childPID(t, w) == c.cmd.Process.Pid {
		t.Fatal("expected a new child process")
	}
}

func TestWorkerCloseStopsChild(t *testing.T) {
	w := newTestWorker(t)
	c := w.child
	w.Close()
	select {
	case <-c.exited:
	default:
		t.Fatal("child still running after Close")
	}
	if c.err != nil {
		t.Fatalf("child did not exit cleanly: %v", c.err)
	}
	_, err := w.Transcribe(context.Background(), speech(1600), 16000, DiarizeOptions{})
	if err == nil || isContextErr(err) {
		t.Fatalf("want a non-context error after Close, got %v", err)
	}
	w.Close() // idempotent
}

func TestWorkerStartError(t *testing.T) {
	_, err := NewWorker(testWorkerCmd, Config{ModelDir: "missing"})
	if err == nil || err.Error() != "no model in missing" {
		t.Fatalf("want the child's start error, got %v", err)
	}
}

func TestWorkerStartupHasDeadline(t *testing.T) {
	w := Worker{newCmd: testWorkerCmd, cfg: Config{ModelDir: "hang"}}
	if c, _, err := w.start(250 * time.Millisecond); err == nil {
		c.stop()
		t.Fatal("hung worker started")
	}
}
func TestPoolReadinessAfterWorkerExit(t *testing.T) {
	w := newTestWorker(t)
	pool, err := NewPool(func(Config) (Engine, error) { return w, nil }, Config{}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer pool.Close()
	c := w.child
	_ = c.cmd.Process.Kill()
	<-c.exited
	w.cfg.ModelDir = "missing"
	if err := pool.Ping(context.Background()); err == nil || strings.Contains(err.Error(), "missing") {
		t.Fatalf("expected generic unavailability, got %v", err)
	}
	w.cfg.ModelDir = ""
	if err := pool.Ping(context.Background()); err != nil {
		t.Fatal(err)
	}
}
