package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"syscall"
	"time"

	"github.com/PhilHem/stt-server/internal/config"
	"github.com/PhilHem/stt-server/internal/model"
	"github.com/PhilHem/stt-server/internal/observe"
	"github.com/PhilHem/stt-server/internal/recognizer"
	"github.com/PhilHem/stt-server/internal/recognizer/remote"
	sherpaengine "github.com/PhilHem/stt-server/internal/recognizer/sherpa"
	"github.com/PhilHem/stt-server/internal/server"
)

// sherpaWorkerArg, as the only argument, runs this binary as a sherpa-onnx
// worker child (see recognizer.Worker) instead of the API server.
const sherpaWorkerArg = "sherpa-worker"

func main() {
	if len(os.Args) == 2 && os.Args[1] == sherpaWorkerArg {
		os.Exit(runSherpaWorker())
	}

	var modelName, cacheDir, logFormat, logLevel, otelEndpoint, backend, grpcEndpoint, vadModel string
	var diarURL, fastDiarURL string
	var maxAudioSec, requestTimeoutSec, fastDiarMaxSec int
	var showVersion bool
	cfg := config.Config{}

	flag.BoolVar(&showVersion, "version", false, "Print version and exit")
	flag.StringVar(&modelName, "model", config.EnvOr("STT_MODEL", ""), "Model name or path (env: STT_MODEL)")
	flag.StringVar(&vadModel, "vad-model", config.EnvOr("STT_VAD_MODEL", ""), "Path to a Silero VAD model; enables VAD-based segmentation (env: STT_VAD_MODEL)")
	flag.StringVar(&diarURL, "diarize-url", config.EnvOr("STT_DIARIZE_URL", ""), "Speaker-diarization service endpoint; enables opt-in diarization (env: STT_DIARIZE_URL)")
	flag.StringVar(&fastDiarURL, "sortformer-url", config.EnvOr("STT_SORTFORMER_URL", ""), "Fast diarization service endpoint (Sortformer); used when the caller hints 1..4 speakers (env: STT_SORTFORMER_URL)")
	flag.IntVar(&fastDiarMaxSec, "sortformer-max-seconds", config.EnvInt("STT_SORTFORMER_MAX_SECONDS", 300), "Max audio length (s) routed to the fast diarizer; longer audio uses pyannote to avoid OOM (env: STT_SORTFORMER_MAX_SECONDS)")
	flag.StringVar(&cfg.DiarizeModel, "diarize-model", config.EnvOr("STT_DIARIZE_MODEL", ""), "Request model name that opts into diarization (env: STT_DIARIZE_MODEL)")
	flag.StringVar(&cacheDir, "cache-dir", config.EnvOr("STT_CACHE_DIR", ""), "Model cache directory (env: STT_CACHE_DIR)")
	flag.IntVar(&cfg.Port, "port", config.EnvInt("STT_PORT", 8000), "HTTP listen port (env: STT_PORT)")
	flag.IntVar(&cfg.NumThreads, "num-threads", config.EnvInt("STT_NUM_THREADS", runtime.NumCPU()), "Inference threads (env: STT_NUM_THREADS)")
	flag.StringVar(&cfg.Provider, "provider", config.EnvOr("STT_PROVIDER", "cpu"), "ONNX Runtime provider: cpu or cuda (env: STT_PROVIDER)")
	flag.StringVar(&logFormat, "log-format", config.EnvOr("STT_LOG_FORMAT", "text"), "Log format: text, json, or journal (env: STT_LOG_FORMAT)")
	flag.StringVar(&logLevel, "log-level", config.EnvOr("STT_LOG_LEVEL", "info"), "Log level: debug, info, warn, error (env: STT_LOG_LEVEL)")
	flag.StringVar(&otelEndpoint, "otel-endpoint", config.EnvOr("OTEL_EXPORTER_OTLP_ENDPOINT", ""), "OTLP gRPC endpoint for traces (env: OTEL_EXPORTER_OTLP_ENDPOINT)")
	flag.IntVar(&cfg.PoolSize, "pool-size", config.EnvInt("STT_POOL_SIZE", 1), "Number of recognizer instances (env: STT_POOL_SIZE)")
	flag.IntVar(&cfg.MaxConcurrent, "max-concurrent", config.EnvInt("STT_MAX_CONCURRENT", 4), "Max concurrent transcription requests (env: STT_MAX_CONCURRENT)")
	flag.IntVar(&cfg.MaxQueue, "max-queue", config.EnvInt("STT_MAX_QUEUE", 8), "Max queued requests waiting for a slot (env: STT_MAX_QUEUE)")
	flag.StringVar(&backend, "backend", config.EnvOr("STT_BACKEND", "sherpa-onnx"), "Inference backend: sherpa-onnx or grpc (env: STT_BACKEND)")
	flag.StringVar(&grpcEndpoint, "grpc-endpoint", config.EnvOr("STT_GRPC_ENDPOINT", "localhost:50051"), "gRPC inference server endpoint (env: STT_GRPC_ENDPOINT)")
	flag.IntVar(&cfg.MaxFileSizeMB, "max-file-size", config.EnvInt("STT_MAX_FILE_SIZE_MB", 100), "Max upload file size in MB (env: STT_MAX_FILE_SIZE_MB)")
	flag.IntVar(&maxAudioSec, "max-audio-duration", config.EnvInt("STT_MAX_AUDIO_DURATION", 600), "Max audio duration in seconds (env: STT_MAX_AUDIO_DURATION)")
	flag.IntVar(&requestTimeoutSec, "request-timeout", config.EnvInt("STT_REQUEST_TIMEOUT", 300), "Request timeout in seconds (env: STT_REQUEST_TIMEOUT)")
	flag.StringVar(&cfg.SpeakerLabel, "speaker-label", config.EnvOr("STT_SPEAKER_LABEL", "Speaker"), "Label prefix for diarized turns in the text (env: STT_SPEAKER_LABEL)")
	flag.Parse()

	cfg.MaxAudioDuration = time.Duration(maxAudioSec) * time.Second
	cfg.RequestTimeout = time.Duration(requestTimeoutSec) * time.Second

	if showVersion {
		fmt.Printf("stt-server %s (commit: %s, built: %s)\n", config.Version, config.Commit, config.BuildTime)
		os.Exit(0)
	}

	if err := observe.SetupLogging(logFormat, logLevel); err != nil {
		slog.Error("invalid logging config", "error", err)
		os.Exit(1)
	}

	// Verify ffmpeg is available (required for audio decoding)
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		slog.Error("ffmpeg not found in PATH (required for audio decoding)")
		os.Exit(1)
	}

	// Initialize tracing (noop if endpoint is empty)
	ctx := context.Background()
	shutdownTracing, err := observe.SetupTracing(ctx, otelEndpoint, "stt-server")
	if err != nil {
		slog.Error("failed to setup tracing", "error", err)
		os.Exit(1)
	}
	defer shutdownTracing(ctx)

	if err := cfg.Validate(); err != nil {
		slog.Error("invalid configuration", "error", err)
		os.Exit(1)
	}

	// Select inference backend and create pool
	pool, poolErr := createPool(backend, modelName, cacheDir, grpcEndpoint, vadModel, diarURL, fastDiarURL, fastDiarMaxSec, logFormat, logLevel, &cfg)
	if poolErr != nil {
		slog.Error("failed to create inference pool", "error", poolErr)
		os.Exit(1)
	}
	defer pool.Close()

	// Publish static info as Prometheus gauges
	metrics := observe.NewMetrics()
	metrics.BuildInfo.WithLabelValues(config.Version, config.Commit, config.BuildTime).Set(1)
	metrics.ModelInfo.WithLabelValues(
		filepath.Base(cfg.ModelDir),
		cfg.Provider,
		fmt.Sprintf("%d", cfg.NumThreads),
	).Set(1)

	slog.Info("model loaded",
		"version", config.Version,
		"backend", backend,
		"model_type", pool.ModelType(),
		"pool_size", pool.Size(),
		"path", cfg.ModelDir,
		"threads", cfg.NumThreads,
		"provider", cfg.Provider,
		"max_concurrent", cfg.MaxConcurrent,
		"max_queue", cfg.MaxQueue,
		"max_file_size_mb", cfg.MaxFileSizeMB,
		"max_audio_duration_s", int(cfg.MaxAudioDuration.Seconds()),
		"request_timeout_s", int(cfg.RequestTimeout.Seconds()),
	)

	srv := server.New(pool, cfg, metrics)

	// Graceful shutdown: drain in-flight requests on SIGTERM/SIGINT
	shutdownCtx, stop := signal.NotifyContext(ctx, syscall.SIGTERM, syscall.SIGINT)
	defer stop()

	// ListenAndServe returns as soon as Shutdown starts; wait for the drain
	// before the deferred pool.Close stops the workers.
	drained := make(chan struct{})
	go func() {
		defer close(drained)
		<-shutdownCtx.Done()
		slog.Info("shutting down, draining in-flight requests...")
		drainCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if err := srv.Shutdown(drainCtx); err != nil {
			slog.Error("shutdown error", "error", err)
		}
	}()

	slog.Info("listening", "port", cfg.Port)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		slog.Error("server stopped", "error", err)
		os.Exit(1)
	}
	<-drained
	slog.Info("server stopped gracefully")
}

// runSherpaWorker serves one sherpa-onnx engine to the parent over fd 3/4.
func runSherpaWorker() int {
	// The parent drains requests on SIGTERM/SIGINT and then closes our input;
	// dying on the same signal would fail the requests it is draining.
	signal.Ignore(syscall.SIGTERM, syscall.SIGINT)
	if err := observe.SetupLogging(config.EnvOr("STT_LOG_FORMAT", "text"), config.EnvOr("STT_LOG_LEVEL", "info")); err != nil {
		slog.Error("invalid logging config", "error", err)
		return 1
	}
	if err := recognizer.ServeWorker(os.NewFile(3, "worker-in"), os.NewFile(4, "worker-out"), sherpaengine.New); err != nil {
		slog.Error("sherpa worker stopped", "error", err)
		return 1
	}
	return 0
}

func createPool(backend, modelName, cacheDir, grpcEndpoint, vadModel, diarURL, fastDiarURL string, fastDiarMaxSec int, logFormat, logLevel string, cfg *config.Config) (*recognizer.Pool, error) {
	switch backend {
	case "sherpa-onnx":
		if modelName == "" {
			return nil, fmt.Errorf("--model or STT_MODEL is required for sherpa-onnx backend")
		}
		modelDir, err := model.Resolve(modelName, cacheDir)
		if err != nil {
			return nil, fmt.Errorf("resolve model: %w", err)
		}
		cfg.ModelDir = modelDir

		// Each pool slot runs sherpa-onnx in its own child process, so a native
		// abort fails one request instead of the whole server.
		exe, err := os.Executable()
		if err != nil {
			return nil, fmt.Errorf("locate own binary: %w", err)
		}
		env := append(os.Environ(), "STT_LOG_FORMAT="+logFormat, "STT_LOG_LEVEL="+logLevel)
		if mb := config.EnvInt("STT_VRAM_BUDGET_MB", 0); mb > 0 && cfg.PoolSize > 1 {
			// Every worker enforces its own budget; split it so their sum stays within the GPU budget.
			env = append(env, fmt.Sprintf("STT_VRAM_BUDGET_MB=%d", max(mb/cfg.PoolSize, 1)))
		}
		newCmd := func() *exec.Cmd {
			cmd := exec.Command(exe, sherpaWorkerArg)
			cmd.Env = env
			return cmd
		}
		return recognizer.NewPool(func(c recognizer.Config) (recognizer.Engine, error) {
			return recognizer.NewWorker(newCmd, c)
		}, recognizer.Config{
			ModelDir:              cfg.ModelDir,
			NumThreads:            cfg.NumThreads,
			Provider:              cfg.Provider,
			VadModel:              vadModel,
			DiarizeURL:            diarURL,
			FastDiarizeURL:        fastDiarURL,
			FastDiarizeMaxSeconds: fastDiarMaxSec,
		}, cfg.PoolSize)

	case "grpc":
		// gRPC backend: each pool slot opens its own connection to the
		// remote inference server. Pool size controls concurrency.
		return recognizer.NewPool(func(_ recognizer.Config) (recognizer.Engine, error) {
			return remote.New(grpcEndpoint)
		}, recognizer.Config{}, cfg.PoolSize)

	default:
		return nil, fmt.Errorf("unknown backend: %s", backend)
	}
}
