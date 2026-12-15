package recognizer

import (
	"bufio"
	"context"
	"encoding/gob"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"time"
	"unsafe"
)

// Worker is an Engine that runs another Engine in a long-lived child process.
// A native crash (e.g. an onnxruntime abort) then ends only the child and fails
// only the request in flight. The child restarts in the background; the failed
// request is not retried.
type Worker struct {
	newCmd    func() *exec.Cmd
	cfg       Config
	modelType string
	sem       chan struct{} // held by whoever uses or replaces the child
	child     *child        // guarded by sem; nil after a failed start
	startErr  error         // guarded by sem
	closed    bool          // guarded by sem
}

// child is one running worker process and its private pipes.
type child struct {
	cmd    *exec.Cmd
	in     *os.File // requests to the child (its fd 3)
	out    *os.File // replies from the child (its fd 4)
	enc    *gob.Encoder
	dec    *gob.Decoder
	exited chan struct{}
	err    error // cmd.Wait result; set before exited is closed
}

type workerHello struct {
	ModelType string
	Err       string
}

// workerRequest is followed on the pipe by Samples raw float32 values.
type workerRequest struct {
	SampleRate int
	Diar       DiarizeOptions
	Samples    int
}

type workerReply struct {
	Result *TranscriptionResult
	Err    string
}

const (
	stopTimeout  = 10 * time.Second
	startTimeout = 2 * time.Minute
)

// NewWorker starts the child that newCmd builds and creates its engine from cfg.
// The child must call ServeWorker with fd 3 as input and fd 4 as output. cfg
// goes over the pipe, so it never appears on a command line.
func NewWorker(newCmd func() *exec.Cmd, cfg Config) (Engine, error) {
	w := &Worker{newCmd: newCmd, cfg: cfg, sem: make(chan struct{}, 1)}
	c, modelType, err := w.start(startTimeout)
	if err != nil {
		return nil, err
	}
	w.child, w.modelType = c, modelType
	return w, nil
}

// Transcribe sends the samples to the child and waits for its reply. If the
// child dies, the error does not wrap a context error. If ctx ends first, the
// child is killed so that the native work stops, and the error wraps ctx.Err().
func (w *Worker) Transcribe(ctx context.Context, samples []float32, sampleRate int, diar DiarizeOptions) (*TranscriptionResult, error) {
	if len(samples) == 0 {
		return &TranscriptionResult{}, nil
	}
	c, err := w.acquire(ctx)
	if err != nil {
		return nil, err
	}
	type result struct {
		reply workerReply
		err   error
	}
	done := make(chan result, 1)
	go func() {
		reply, err := c.transcribe(samples, sampleRate, diar)
		done <- result{reply, err}
	}()

	select {
	case r := <-done:
		if r.err != nil {
			slog.Error("worker died during transcription; restarting", "pid", c.cmd.Process.Pid, "error", r.err)
			w.restart()
			return nil, r.err
		}
		<-w.sem
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if r.reply.Err != "" {
			return nil, errors.New(r.reply.Err)
		}
		return r.reply.Result, nil
	case <-ctx.Done():
		// Native inference has no cancellation API. Stop this worker before reusing its slot.
		_ = c.fail(ctx.Err())
		<-done // the sender stops reading samples once the pipes are broken
		slog.Warn("worker killed after request ended; restarting", "pid", c.cmd.Process.Pid, "error", ctx.Err())
		w.restart()
		return nil, fmt.Errorf("inference timed out: %w", ctx.Err())
	}
}

// acquire waits for exclusive use of a running child. If the child is down, it
// starts one and waits for it, once. On success the caller holds sem.
func (w *Worker) acquire(ctx context.Context) (*child, error) {
	for tried := false; ; tried = true {
		// Checked first so an expired request never kills a healthy child.
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("inference timed out: %w", err)
		}
		select {
		case w.sem <- struct{}{}:
		case <-ctx.Done():
			return nil, fmt.Errorf("inference timed out: %w", ctx.Err())
		}
		if err := ctx.Err(); err != nil {
			<-w.sem
			return nil, err
		}
		if w.closed {
			<-w.sem
			return nil, errors.New("worker closed")
		}
		if c := w.child; c != nil {
			select {
			case <-c.exited: // died while idle, e.g. OOM-killed; replace it before this request
				w.startErr = c.fail(errors.New("exited while idle"))
				slog.Error("worker died while idle; restarting", "pid", c.cmd.Process.Pid, "error", w.startErr)
			default:
				return c, nil
			}
		}
		if tried {
			err := w.startErr
			<-w.sem
			return nil, err
		}
		w.restart()
	}
}

// restart replaces the child in the background. The caller holds sem and hands
// it to the restart, which releases it when the new child is up or has failed.
func (w *Worker) restart() {
	w.child = nil
	go func() {
		defer func() { <-w.sem }()
		w.child, _, w.startErr = w.start(startTimeout)
		if w.startErr != nil {
			slog.Error("worker restart failed", "error", w.startErr)
		}
	}()
}

// start launches a child and waits until its engine is ready.
func (w *Worker) start(timeout time.Duration) (*child, string, error) {
	inR, inW, err := os.Pipe()
	if err != nil {
		return nil, "", err
	}
	outR, outW, err := os.Pipe()
	if err != nil {
		inR.Close()
		inW.Close()
		return nil, "", err
	}
	cmd := w.newCmd()
	// Private pipes on fd 3/4 keep the protocol off stdout, where native libraries may print.
	cmd.ExtraFiles = []*os.File{inR, outW}
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	err = cmd.Start()
	inR.Close()
	outW.Close()
	if err != nil {
		inW.Close()
		outR.Close()
		return nil, "", fmt.Errorf("start worker: %w", err)
	}
	c := &child{cmd: cmd, in: inW, out: outR, enc: gob.NewEncoder(inW), dec: gob.NewDecoder(outR), exited: make(chan struct{})}
	go func() {
		c.err = cmd.Wait()
		close(c.exited)
	}()

	// A stuck native initializer must not hold the pool slot indefinitely.
	timer := time.AfterFunc(timeout, func() { _ = cmd.Process.Kill() })
	defer timer.Stop()
	var hello workerHello
	if err := c.enc.Encode(w.cfg); err != nil {
		return nil, "", c.fail(err)
	}
	if err := c.dec.Decode(&hello); err != nil {
		return nil, "", c.fail(err)
	}
	if !timer.Stop() {
		return nil, "", c.fail(errors.New("worker startup timed out"))
	}
	if hello.Err != "" {
		c.stop()
		return nil, "", errors.New(hello.Err)
	}
	slog.Info("worker started", "pid", cmd.Process.Pid, "model_type", hello.ModelType)
	return c, hello.ModelType, nil
}

// Close stops the child once no request uses it.
func (w *Worker) Close() {
	w.sem <- struct{}{}
	defer func() { <-w.sem }()
	if w.closed {
		return
	}
	w.closed = true
	if w.child != nil {
		w.child.stop()
	}
}

// Ping waits for a live engine, including a replacement after a crash.
func (w *Worker) Ping(ctx context.Context) error {
	if _, err := w.acquire(ctx); err != nil {
		return errors.New("recognizer unavailable")
	}
	<-w.sem
	return nil
}

// ModelType returns the model type the first child reported.
func (w *Worker) ModelType() string {
	return w.modelType
}

func (c *child) transcribe(samples []float32, sampleRate int, diar DiarizeOptions) (workerReply, error) {
	var reply workerReply
	err := c.enc.Encode(workerRequest{SampleRate: sampleRate, Diar: diar, Samples: len(samples)})
	if err == nil {
		_, err = c.in.Write(sampleBytes(samples))
	}
	if err == nil {
		err = c.dec.Decode(&reply)
	}
	if err != nil {
		return reply, c.fail(err)
	}
	return reply, nil
}

// stop closes the child's input so that ServeWorker returns, and kills the
// child if it does not exit in time.
func (c *child) stop() {
	c.in.Close()
	select {
	case <-c.exited:
	case <-time.After(stopTimeout):
		slog.Warn("worker did not exit; killing", "pid", c.cmd.Process.Pid)
	}
	_ = c.fail(nil)
}

// fail kills the child, reaps it and reports why it is gone. It is idempotent.
func (c *child) fail(cause error) error {
	_ = c.cmd.Process.Kill()
	<-c.exited
	c.in.Close()
	c.out.Close()
	return fmt.Errorf("worker exited (%v): %v", c.err, cause)
}

// ServeWorker is the child side of Worker. It creates one engine from the
// Config that the parent sends, then serves requests one at a time until the
// parent closes in.
func ServeWorker(in io.Reader, out io.Writer, factory EngineFactory) error {
	br := bufio.NewReader(in) // an io.ByteReader stops gob from reading past a header into the samples
	dec, enc := gob.NewDecoder(br), gob.NewEncoder(out)
	var cfg Config
	if err := dec.Decode(&cfg); err != nil {
		return fmt.Errorf("read config: %w", err)
	}
	eng, err := factory(cfg)
	if err != nil {
		return errors.Join(err, enc.Encode(workerHello{Err: err.Error()}))
	}
	defer eng.Close()
	if err := enc.Encode(workerHello{ModelType: eng.ModelType()}); err != nil {
		return err
	}
	for {
		var req workerRequest
		if err := dec.Decode(&req); err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}
		samples := make([]float32, req.Samples)
		if _, err := io.ReadFull(br, sampleBytes(samples)); err != nil {
			return err
		}
		res, err := eng.Transcribe(context.Background(), samples, req.SampleRate, req.Diar)
		reply := workerReply{Result: res}
		if err != nil {
			reply.Err = err.Error()
		}
		if err := enc.Encode(reply); err != nil {
			return err
		}
	}
}

// sampleBytes views samples as bytes without a copy. Parent and child are the
// same binary on the same host, so the byte order matches.
func sampleBytes(s []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(s))), 4*len(s))
}
