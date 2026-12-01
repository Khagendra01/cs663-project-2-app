package com.cs663.dogbackend;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.util.List;

// Unit tests for the v3 attempt-frame buffer: sampling gap, selection
// bounds, and the agreement mapping shown on the result card.
public class AttemptFrameBufferTest {

    private static byte[] jpeg(int n) {
        return new byte[n];
    }

    @Test
    public void gapIsEnforced() {
        AttemptFrameBuffer b = new AttemptFrameBuffer();
        assertTrue(b.offer(0, jpeg(10)));
        assertFalse(b.offer(200, jpeg(10)));   // inside the 450 ms gap
        assertTrue(b.offer(500, jpeg(10)));
        assertEquals(2, b.size());
    }

    @Test
    public void selectNeedsMinimumFrames() {
        AttemptFrameBuffer b = new AttemptFrameBuffer();
        for (int i = 0; i < 5; i++) b.offer(i * 500L, jpeg(10));
        assertTrue(b.select(6, 15).isEmpty());
    }

    @Test
    public void selectIsEvenAndIncludesEndpoints() {
        AttemptFrameBuffer b = new AttemptFrameBuffer();
        for (int i = 0; i < 40; i++) b.offer(i * 500L, jpeg(10));
        List<AttemptFrameBuffer.Frame> sel = b.select(6, 15);
        assertEquals(15, sel.size());
        assertEquals(0, sel.get(0).tMs);
        assertEquals(39 * 500L, sel.get(sel.size() - 1).tMs);
        for (int i = 1; i < sel.size(); i++) {
            assertTrue(sel.get(i).tMs > sel.get(i - 1).tMs);
        }
    }

    @Test
    public void selectReturnsAllWhenFew() {
        AttemptFrameBuffer b = new AttemptFrameBuffer();
        for (int i = 0; i < 8; i++) b.offer(i * 500L, jpeg(10));
        assertEquals(8, b.select(6, 15).size());
    }

    @Test
    public void bufferStaysBounded() {
        AttemptFrameBuffer b = new AttemptFrameBuffer();
        for (int i = 0; i < 400; i++) b.offer(i * 500L, jpeg(10));
        assertTrue(b.size() <= AttemptFrameBuffer.MAX_FRAMES);
        List<AttemptFrameBuffer.Frame> sel = b.select(6, 15);
        assertEquals(15, sel.size());
        assertEquals(0, sel.get(0).tMs); // first frame survives thinning
    }

    @Test
    public void agreementMapping() {
        assertEquals("AGREES WITH PHONE", AttemptReview.agreement("SUCCESS", "SUCCESS"));
        assertEquals("DIFFERS FROM PHONE", AttemptReview.agreement("EARLY_BREAK", "SUCCESS"));
        assertEquals("INCONCLUSIVE COMPARISON", AttemptReview.agreement("SUCCESS", "UNCERTAIN"));
        assertEquals("INCONCLUSIVE COMPARISON", AttemptReview.agreement("UNCERTAIN", "SUCCESS"));
        assertEquals("INCONCLUSIVE COMPARISON", AttemptReview.agreement("SUCCESS", null));
    }
}
