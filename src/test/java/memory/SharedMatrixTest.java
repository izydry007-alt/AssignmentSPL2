package memory;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

public class SharedMatrixTest {

    @Test
    void testReadRowMajorDimensionsAndDefensiveCopy() {
        double[][] source = {
                {1.5, -2.0, 3.25},
                {0.0, 4.0, -5.5}
        };
        SharedMatrix matrix = new SharedMatrix(source);

        assertEquals(2, matrix.length());
        assertEquals(3, matrix.cols());

        // Mutating original array must not affect matrix contents.
        source[0][0] = 999.0;

        double[][] actual = matrix.readRowMajor();
        assertArrayEquals(new double[]{1.5, -2.0, 3.25}, actual[0], 0.0);
        assertArrayEquals(new double[]{0.0, 4.0, -5.5}, actual[1], 0.0);

        // Mutating returned snapshot must not affect internal matrix state.
        actual[1][2] = -999.0;
        assertEquals(-5.5, matrix.readRowMajor()[1][2], 0.0);
    }

    @Test
    void testEmptyMatrixBoundary() {
        SharedMatrix empty = new SharedMatrix(new double[0][]);
        assertEquals(0, empty.length());
        assertEquals(0, empty.cols());
        assertEquals(0, empty.readRowMajor().length);
    }

    @Test
    void testViewHalfOpenRangeSharedRowsAndBoundsValidation() {
        SharedMatrix matrix = new SharedMatrix(new double[][]{
                {1.0, 2.0},
                {3.0, 4.0},
                {5.0, 6.0}
        });

        SharedMatrix sub = matrix.view(1, 3);
        assertEquals(2, sub.length());
        assertEquals(2, sub.cols());
        assertSame(matrix.get(1), sub.get(0));
        assertSame(matrix.get(2), sub.get(1));
        assertArrayEquals(new double[]{3.0, 4.0}, sub.readRowMajor()[0], 0.0);
        assertArrayEquals(new double[]{5.0, 6.0}, sub.readRowMajor()[1], 0.0);

        assertThrows(IndexOutOfBoundsException.class, () -> matrix.view(-1, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> matrix.view(0, 4));
        assertThrows(IndexOutOfBoundsException.class, () -> matrix.view(1, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> matrix.view(2, 1));
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testConcurrentDisjointRowWrites() throws Exception {
        final int rows = 8;
        final int cols = 64;
        final SharedMatrix matrix = new SharedMatrix(rows, cols);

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
    void testConcurrentReadRowMajorWithReversedAndAliasedViews() throws Exception {
        final int cols = 32;
        final int iterations = 400;
        final SharedVector v0 = new SharedVector(cols);
        final SharedVector v1 = new SharedVector(cols);

        final SharedMatrix viewForward = new SharedMatrix(new SharedVector[]{v0, v1});
        // Reversed order checks lock-ordering deadlock prevention; duplicate v1 checks id deduplication.
        final SharedMatrix viewReversedAliased = new SharedMatrix(new SharedVector[]{v1, v0, v1});

        final CountDownLatch startGate = new CountDownLatch(1);
        final AtomicReference<Throwable> failure = new AtomicReference<>();

        Thread writer = new Thread(() -> {
            try {
                startGate.await();
                for (int it = 1; it <= iterations; it++) {
                    v0.writeLock();
                    try {
                        for (int c = 0; c < cols; c++) {
                            v0.set(c, it);
                        }
                    } finally {
                        v0.writeUnlock();
                    }
                    v1.writeLock();
                    try {
                        for (int c = 0; c < cols; c++) {
                            v1.set(c, it * 10.0);
                        }
                    } finally {
                        v1.writeUnlock();
                    }
                }
            } catch (Throwable t) {
                failure.compareAndSet(null, t);
            }
        });

        Thread reader1 = new Thread(() -> {
            try {
                startGate.await();
                for (int it = 0; it < iterations; it++) {
                    double[][] snap = viewForward.readRowMajor();
                    for (double[] row : snap) {
                        assertRowUniform(row);
                    }
                }
            } catch (Throwable t) {
                failure.compareAndSet(null, t);
            }
        });

        Thread reader2 = new Thread(() -> {
            try {
                startGate.await();
                for (int it = 0; it < iterations; it++) {
                    double[][] snap = viewReversedAliased.readRowMajor();
                    for (double[] row : snap) {
                        assertRowUniform(row);
                    }
                    // Indices 0 and 2 reference the same SharedVector v1, so both must match.
                    assertArrayEquals(snap[0], snap[2], 0.0);
                }
            } catch (Throwable t) {
                failure.compareAndSet(null, t);
            }
        });

        writer.start();
        reader1.start();
        reader2.start();
        startGate.countDown();
        writer.join();
        reader1.join();
        reader2.join();

        assertNull(failure.get());
        double[][] finalSnap = viewForward.readRowMajor();
        for (int c = 0; c < cols; c++) {
            assertEquals(iterations, finalSnap[0][c], 0.0);
            assertEquals(iterations * 10.0, finalSnap[1][c], 0.0);
        }
    }

    private static void assertRowUniform(double[] row) {
        double first = row[0];
        for (int c = 1; c < row.length; c++) {
            if (row[c] != first) {
                throw new AssertionError("Torn row read detected: " + first + " vs " + row[c]);
            }
        }
    }
}