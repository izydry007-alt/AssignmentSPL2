// Adjust package to match SharedMatrix's package (e.g., memory).
package memory;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

public class SharedMatrixTest {

    @Test
    void testLoadAndReadRowMajorNormalAndDefensiveCopy() {
        double[][] source = {
                {1.5, -2.0, 3.25},
                {0.0, 4.0, -5.5}
        };
        SharedMatrix matrix = new SharedMatrix();
        matrix.loadRowMajor(source);

        // Mutating original array must not affect matrix contents.
        source[0][0] = 999.0;

        double[][] actual = matrix.readRowMajor();
        assertEquals(2, actual.length);
        assertArrayEquals(new double[]{1.5, -2.0, 3.25}, actual[0], 0.0);
        assertArrayEquals(new double[]{0.0, 4.0, -5.5}, actual[1], 0.0);

        // Mutating returned snapshot must not affect internal matrix state.
        actual[1][2] = -999.0;
        assertEquals(-5.5, matrix.readRowMajor()[1][2], 0.0);
    }

    @Test
    void testLoadRowMajorOverwriteWithDifferentDimensions() {
        SharedMatrix matrix = new SharedMatrix();
        matrix.loadRowMajor(new double[][]{{1.0, 2.0}, {3.0, 4.0}});
        matrix.loadRowMajor(new double[][]{{10.0, 20.0, 30.0}});

        double[][] actual = matrix.readRowMajor();
        assertEquals(1, actual.length);
        assertArrayEquals(new double[]{10.0, 20.0, 30.0}, actual[0], 0.0);
    }

    @Test
    void testLoadRowMajorInvalidAndBoundaryInputs() {
        SharedMatrix matrix = new SharedMatrix();

        // Single 1x1 matrix boundary case
        matrix.loadRowMajor(new double[][]{{42.0}});
        assertArrayEquals(new double[]{42.0}, matrix.readRowMajor()[0], 0.0);

        // Special IEEE-754 values
        matrix.loadRowMajor(new double[][]{{Double.MAX_VALUE, -Double.MIN_VALUE, 0.0}});
        assertArrayEquals(new double[]{Double.MAX_VALUE, -Double.MIN_VALUE, 0.0}, matrix.readRowMajor()[0], 0.0);

        // Invalid inputs
        assertThrows(IllegalArgumentException.class, () -> matrix.loadRowMajor(null));
        assertThrows(IllegalArgumentException.class, () -> matrix.loadRowMajor(new double[0][]));
        assertThrows(IllegalArgumentException.class, () -> matrix.loadRowMajor(new double[][]{{1.0, 2.0}, {3.0}}));
        assertThrows(IllegalArgumentException.class, () -> matrix.loadRowMajor(new double[][]{{1.0}, null}));
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testConcurrentDisjointRowWrites() throws Exception {
        final int rows = 8;
        final int cols = 64;
        final double[][] init = new double[rows][cols];
        final SharedMatrix matrix = new SharedMatrix();
        matrix.loadRowMajor(init);

        final CountDownLatch startGate = new CountDownLatch(1);
        final AtomicReference<Throwable> failure = new AtomicReference<>();
        Thread[] threads = new Thread[rows];

        for (int r = 0; r < rows; r++) {
            final int rowIdx = r;
            threads[r] = new Thread(() -> {
                try {
                    startGate.await();
                    SharedVector row = matrix.get(rowIdx);
                    row.writeLock();
                    try {
                        for (int c = 0; c < cols; c++) {
                            row.set(c, rowIdx * 1000.0 + c);
                        }
                    } finally {
                        row.writeUnlock();
                    }
                } catch (Throwable t) {
                    failure.compareAndSet(null, t);
                }
            });
            threads[r].start();
        }

        startGate.countDown();
        for (Thread t : threads) {
            t.join();
        }

        assertNull(failure.get());
        double[][] result = matrix.readRowMajor();
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                assertEquals(r * 1000.0 + c, result[r][c], 0.0);
            }
        }
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testConcurrentReadWriteNoTornSnapshotAndNoDeadlock() throws Exception {
        final int cols = 32;
        final int iterations = 500;
        final SharedMatrix matrix = new SharedMatrix();
        matrix.loadRowMajor(new double[1][cols]);

        final CountDownLatch startGate = new CountDownLatch(1);
        final AtomicReference<Throwable> failure = new AtomicReference<>();

        Thread writer = new Thread(() -> {
            try {
                startGate.await();
                for (int it = 1; it <= iterations; it++) {
                    double[] next = new double[cols];
                    for (int c = 0; c < cols; c++) {
                        next[c] = it;
                    }
                    matrix.loadRowMajor(new double[][]{next});
                }
            } catch (Throwable t) {
                failure.compareAndSet(null, t);
            }
        });

        Thread reader = new Thread(() -> {
            try {
                startGate.await();
                for (int it = 0; it < iterations; it++) {
                    double[][] snap = matrix.readRowMajor();
                    double first = snap[0][0];
                    for (int c = 1; c < snap[0].length; c++) {
                        if (snap[0][c] != first) {
                            throw new AssertionError("Torn read detected: " + first + " vs " + snap[0][c]);
                        }
                    }
                }
            } catch (Throwable t) {
                failure.compareAndSet(null, t);
            }
        });

        writer.start();
        reader.start();
        startGate.countDown();
        writer.join();
        reader.join();

        assertNull(failure.get());
        double[][] finalSnap = matrix.readRowMajor();
        for (int c = 0; c < cols; c++) {
            assertEquals(iterations, finalSnap[0][c], 0.0);
        }
    }
}