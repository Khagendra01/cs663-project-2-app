package com.cs663.dogbackend;

// One Model B v3 whole-attempt review: the video-trained Gemini's
// independent judgment of the attempt, shown next to (never instead of)
// the phone's verdict. The phone verdict is not sent to v3; agreement is
// computed here, after v3 answers.
public class AttemptReview {

    public String status = "UNAVAILABLE"; // OK | UNAVAILABLE
    public String reviewVerdict;          // SUCCESS | EARLY_BREAK | UNCERTAIN
    public String coachingNote = "";
    public int frameCount;
    public long latencyMs;
    public String endpointId = "";
    public String error;

    public boolean ok() {
        return "OK".equals(status) && reviewVerdict != null;
    }

    // How the review compares with the phone's verdict. UNCERTAIN on
    // either side makes the comparison inconclusive, never a disagreement.
    public static String agreement(String phoneVerdict, String reviewVerdict) {
        if (reviewVerdict == null) return "INCONCLUSIVE COMPARISON";
        if ("UNCERTAIN".equals(phoneVerdict) || "UNCERTAIN".equals(reviewVerdict)) {
            return "INCONCLUSIVE COMPARISON";
        }
        return phoneVerdict.equals(reviewVerdict) ? "AGREES WITH PHONE" : "DIFFERS FROM PHONE";
    }
}
