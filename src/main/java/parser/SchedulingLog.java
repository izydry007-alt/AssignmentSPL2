package parser;

import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import scheduling.TiredThread;

import java.io.BufferedWriter;
import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

public final class SchedulingLog implements Closeable {
    static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";

    private final BufferedWriter writer;

    public SchedulingLog(Path path) throws IOException {
        this.writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8);
        writer.write(TASK_HEADER);
        writer.write('\n');
    }

    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks) {
        try {
            for (KernelTask task : tasks) {
                writer.write(batch + "," + epoch + "," + step + ","
                        + kernel.logName() + "," + target + ","
                        + task.getIndex() + "," + task.getWorkerId() + ","
                        + task.getFirst() + "," + task.getLast() + ","
                        + task.getStartNs() + "," + task.getEndNs() + "\n");
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public void workers(TiredThread[] workers) {
        try {
            writer.write('\n');
            writer.write(WORKER_HEADER);
            writer.write('\n');
            for (TiredThread worker : workers) {
                writer.write(worker.getWorkerId() + "," + worker.getFatigue() + ","
                        + worker.getTimeUsed() + "," + worker.getTimeIdle() + "\n");
            }

            double sum = 0.0;
            for (TiredThread worker : workers) {
                sum += worker.getFatigue();
            }
            double avg = sum / workers.length;

            double fairnessScore = 0.0;
            for (TiredThread worker : workers) {
                double diff = worker.getFatigue() - avg;
                fairnessScore += diff * diff;
            }
            writer.write("fairness,"+fairnessScore);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Override
    public void close() throws IOException {
        writer.close();
    }
}
