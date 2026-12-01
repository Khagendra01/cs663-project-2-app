package com.cs663.dogbackend;

import java.util.ArrayList;
import java.util.List;

// Bounded buffer of whole attempt frames for the Model B v3 whole-attempt
// review. Frames are offered during an attempt (about 2 per second, whole
// frames matching the v3 training representation) and, at the verdict, an
// evenly spaced selection of 6-15 is sent to the backend. The buffer never
// holds more than MAX_FRAMES frames or MAX_BYTES of JPEG data: when full,
// interior frames are thinned so coverage of the whole attempt survives.
public class AttemptFrameBuffer {

    public static class Frame {
        public final long tMs;
        public final byte[] jpeg;

        Frame(long tMs, byte[] jpeg) {
            this.tMs = tMs;
            this.jpeg = jpeg;
        }
    }

    static final int MAX_FRAMES = 90;
    static final int MAX_BYTES = 4 * 1024 * 1024;
    static final long MIN_GAP_MS = 450;

    private final List<Frame> frames = new ArrayList<>();
    private long lastTMs = -1;
    private int bytes = 0;

    public synchronized void reset() {
        frames.clear();
        lastTMs = -1;
        bytes = 0;
    }

    // Cheap pre-check so the caller only pays the JPEG encode when the
    // frame will actually be kept.
    public synchronized boolean shouldOffer(long tMs) {
        return frames.isEmpty() || tMs - lastTMs >= MIN_GAP_MS;
    }

    public synchronized boolean offer(long tMs, byte[] jpeg) {
        if (jpeg == null || jpeg.length == 0) return false;
        if (!shouldOffer(tMs)) return false;
        while (frames.size() >= MAX_FRAMES || bytes + jpeg.length > MAX_BYTES) {
            if (!thin()) break;
        }
        if (frames.size() >= MAX_FRAMES || bytes + jpeg.length > MAX_BYTES) return false;
        frames.add(new Frame(tMs, jpeg));
        lastTMs = tMs;
        bytes += jpeg.length;
        return true;
    }

    // Drop every second interior frame, keeping the first and newest so the
    // attempt's coverage and endpoints survive. Returns false when there is
    // nothing left to thin.
    private boolean thin() {
        if (frames.size() <= 4) return false;
        List<Frame> kept = new ArrayList<>();
        for (int i = 0; i < frames.size(); i++) {
            if (i % 2 == 0 || i == frames.size() - 1) kept.add(frames.get(i));
        }
        if (kept.size() == frames.size()) return false;
        frames.clear();
        frames.addAll(kept);
        bytes = 0;
        for (Frame f : frames) bytes += f.jpeg.length;
        return true;
    }

    // Evenly spaced selection of at most max frames, always including the
    // first and last observed frames. Returns empty when fewer than min
    // distinct frames were buffered (never duplicate frames to reach min).
    public synchronized List<Frame> select(int min, int max) {
        List<Frame> out = new ArrayList<>();
        if (frames.size() < min) return out;
        int n = Math.min(max, frames.size());
        if (n == frames.size()) {
            out.addAll(frames);
            return out;
        }
        for (int i = 0; i < n; i++) {
            int idx = (int) Math.round(i * (frames.size() - 1) / (double) (n - 1));
            out.add(frames.get(idx));
        }
        return out;
    }

    public synchronized int size() {
        return frames.size();
    }
}
