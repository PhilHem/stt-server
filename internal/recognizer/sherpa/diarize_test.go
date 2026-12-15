package sherpa

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestDiarizerWAV(t *testing.T) {
	samples := []float32{-2, -1, 0, 1, 2}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		file, _, err := r.FormFile("file")
		if err != nil {
			t.Error(err)
			http.Error(w, "bad multipart", 400)
			return
		}
		defer file.Close()
		got, err := io.ReadAll(file)
		if err != nil || len(got) != 54 || string(got[:4]) != "RIFF" || binary.LittleEndian.Uint32(got[24:]) != 16000 ||
			binary.LittleEndian.Uint32(got[40:]) != 10 || !bytes.Equal(got[44:], []byte{0, 128, 1, 128, 0, 0, 255, 127, 255, 127}) {
			t.Errorf("wrong WAV: %x, %v", got, err)
		}
		io.WriteString(w, `{"segments":[{"start":0,"end":1,"speaker":2}]}`)
	}))
	defer srv.Close()
	segs, err := newHTTPDiarizer(srv.URL).segments(context.Background(), samples, 16000)
	if err != nil || len(segs) != 1 || segs[0].speaker != 2 || len(segs[0].samples) != len(samples) {
		t.Fatalf("segments %v, %v", segs, err)
	}
}
