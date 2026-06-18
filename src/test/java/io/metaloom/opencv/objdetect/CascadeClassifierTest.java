package io.metaloom.opencv.objdetect;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/**
 * Verifies that the {@link CascadeClassifier} stub throws {@link UnsupportedOperationException}
 * on construction, because {@code cv::CascadeClassifier} was removed in OpenCV 5.x.
 */
class CascadeClassifierTest {

    @Test
    void testConstructorThrowsUnsupported() {
        UnsupportedOperationException ex = assertThrows(UnsupportedOperationException.class,
                CascadeClassifier::new);
        assertTrue(ex.getMessage().contains("OpenCV 5"),
                "Exception message should mention the OpenCV 5 removal: " + ex.getMessage());
    }
}
