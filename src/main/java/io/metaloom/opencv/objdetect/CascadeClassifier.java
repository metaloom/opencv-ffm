package io.metaloom.opencv.objdetect;

import java.util.List;

import io.metaloom.opencv.core.Mat;
import io.metaloom.opencv.core.Rect;

/**
 * Stub for {@code cv::CascadeClassifier}.
 * <p>
 * <strong>OpenCV 5.x removed the Haar/LBP {@code CascadeClassifier} from the
 * upstream API.</strong> DNN-based detectors (e.g. {@code cv::FaceDetectorYN})
 * are the recommended replacement. This class is retained as a binary-compatible
 * stub so downstream code continues to compile; every operation now throws
 * {@link UnsupportedOperationException}.
 * <p>
 * For face detection, migrate to one of:
 * <ul>
 *   <li>An InspireFace / dlib / InsightFace facedetect module (already supported in video4j).</li>
 *   <li>A DNN-based face detector loaded through {@code cv::FaceDetectorYN}
 *       once that surface is added to opencv-ffm.</li>
 * </ul>
 */
public class CascadeClassifier {

    private static final String MESSAGE = "cv::CascadeClassifier was removed in OpenCV 5.x. "
            + "Use a DNN-based detector (e.g. FaceDetectorYN) or an alternative face detector backend.";

    public CascadeClassifier() {
        throw new UnsupportedOperationException(MESSAGE);
    }

    public boolean load(String path) {
        throw new UnsupportedOperationException(MESSAGE);
    }

    public List<Rect> detectMultiScale(Mat mat) {
        throw new UnsupportedOperationException(MESSAGE);
    }

    public List<Rect> detectMultiScale(Mat mat, double scaleFactor, int minNeighbors, int flags,
            int minSizeWidth, int minSizeHeight) {
        throw new UnsupportedOperationException(MESSAGE);
    }

    public void release() {
        // no-op
    }
}
