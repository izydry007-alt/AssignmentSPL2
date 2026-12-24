// Adjust package to match TiredExecutor's package (e.g., scheduling).
package scheduling;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

public class TiredExecutorTest {

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testSubmitAllRunsEveryTaskExactlyOnceAcrossThreadCounts() {
        int[] threadCounts = {1, 2, 4, 8};
        for (int n : threadCounts) {
            TiredExecutor executor = new TiredExecutor(n);
            try {
                int numTasks = 25;
                AtomicInteger[] counts = new AtomicInteger[numTasks];
                List<Runnable> tasks = new ArrayList<>();
                for (int i = 0; i < numTasks; i++) {
                    counts[i] = new AtomicInteger(0);
                    final int idx = i;
                    tasks.add(() -> counts[idx].incrementAndGet());
                }

                executor.submitAll(tasks);

                for (int i = 0; i < numTasks; i++) {
                    assertEquals(1, counts[i].get(), "Task " + i + " did not run exactly once for n=" + n);
                }
            } finally {
                executor.shutdown();
            }
        }
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testSubmitAllActsAsBarrierBeforeReturning() {
        TiredExecutor executor = new TiredExecutor(3);
        try {
            int numTasks = 6;
            AtomicInteger completed = new AtomicInteger(0);
            List<Runnable> tasks = new ArrayList<>();
            for (int i = 0; i < numTasks; i++) {
                final int sleepMs = (i % 2 == 0) ? 30 : 5;
                tasks.add(() -> {
                    try {
                        Thread.sleep(sleepMs);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                    completed.incrementAndGet();
                });
            }

            executor.submitAll(tasks);
            assertEquals(numTasks, completed.get(), "submitAll returned before all tasks finished");
        } finally {
            executor.shutdown();
        }
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testSubmitAllVisibilityAcrossBatches() {
        TiredExecutor executor = new TiredExecutor(4);
        try {
            final int size = 100;
            // Plain non-volatile array verifies happens-before guarantees across batches.
            final int[] shared = new int[size];

            List<Runnable> writers = new ArrayList<>();
            for (int i = 0; i < size; i++) {
                final int idx = i;
                writers.add(() -> shared[idx] = idx * 3 + 7);
            }
            executor.submitAll(writers);

            final boolean[] ok = new boolean[size];
            List<Runnable> readers = new ArrayList<>();
            for (int i = 0; i < size; i++) {
                final int idx = i;
                readers.add(() -> ok[idx] = (shared[idx] == idx * 3 + 7));
            }
            executor.submitAll(readers);

            for (int i = 0; i < size; i++) {
                assertTrue(ok[i], "Visibility failure at index " + i);
            }
        } finally {
            executor.shutdown();
        }
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testSubmitAllEmptyBatchAndSingleTaskBoundary() {
        TiredExecutor executor = new TiredExecutor(4);
        try {
            executor.submitAll(Collections.<Runnable>emptyList());

            AtomicInteger ran = new AtomicInteger(0);
            executor.submitAll(Collections.singletonList((Runnable) ran::incrementAndGet));
            assertEquals(1, ran.get());
        } finally {
            executor.shutdown();
        }
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testSubmitAllCancellationStopsNewSubmissionsAndRemainsUsable() {
        TiredExecutor executor = new TiredExecutor(2);
        try {
            final AtomicBoolean inFlightFinished = new AtomicBoolean(false);
            final AtomicInteger executedCount = new AtomicInteger(0);
            final CountDownLatch inFlightStarted = new CountDownLatch(1);
            final CountDownLatch allowThrow = new CountDownLatch(1);

            List<Runnable> batch = new ArrayList<>();
            // Task 0 stays running while Task 1 throws, verifying executor waits for running tasks.
            batch.add(() -> {
                executedCount.incrementAndGet();
                inFlightStarted.countDown();
                try {
                    Thread.sleep(50);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } finally {
                    inFlightFinished.set(true);
                }
            });
            batch.add(() -> {
                try {
                    inFlightStarted.await();
                    allowThrow.await();
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                executedCount.incrementAndGet();
                throw new ArithmeticException("non-finite value");
            });
            for (int i = 2; i < 12; i++) {
                batch.add(() -> {
                    try {
                        Thread.sleep(30);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                    executedCount.incrementAndGet();
                });
            }

            allowThrow.countDown();
            assertThrows(RuntimeException.class, () -> executor.submitAll(batch));
            assertTrue(inFlightFinished.get(), "Executor returned before in-flight task completed");
            assertTrue(executedCount.get() < batch.size(), "Cancelled batch should not execute all queued tasks");

            // Executor must stay healthy after cancellation.
            AtomicInteger recoveryCount = new AtomicInteger(0);
            List<Runnable> recovery = new ArrayList<>();
            for (int i = 0; i < 5; i++) {
                recovery.add(recoveryCount::incrementAndGet);
            }
            executor.submitAll(recovery);
            assertEquals(5, recoveryCount.get());
        } finally {
            executor.shutdown();
        }
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testShutdownIdempotentAndTerminatesCleanly() {
        // Immediate shutdown with no submitted tasks
        TiredExecutor idleExecutor = new TiredExecutor(3);
        idleExecutor.shutdown();
        idleExecutor.shutdown(); // Calling more than once must be a safe no-op.

        // Shutdown after normal work
        TiredExecutor usedExecutor = new TiredExecutor(2);
        AtomicInteger count = new AtomicInteger(0);
        List<Runnable> tasks = new ArrayList<>();
        for (int i = 0; i < 4; i++) {
            tasks.add(count::incrementAndGet);
        }
        usedExecutor.submitAll(tasks);
        assertEquals(4, count.get());
        usedExecutor.shutdown();
        usedExecutor.shutdown();
    }

    @Test
    @Timeout(value = 5, unit = TimeUnit.SECONDS)
    void testShutdownAfterCancelledBatch() {
        TiredExecutor executor = new TiredExecutor(2);
        List<Runnable> failing = Collections.singletonList(() -> {
            throw new ArithmeticException("boom");
        });
        assertThrows(RuntimeException.class, () -> executor.submitAll(failing));
        assertDoesNotThrow(executor::shutdown);
    }

    @Test
    void testInvalidWorkerCount() {
        assertThrows(IllegalArgumentException.class, () -> new TiredExecutor(0));
        assertThrows(IllegalArgumentException.class, () -> new TiredExecutor(-2));
    }
}