package parser;

import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import scheduling.TiredThread;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

public final class SchedulingLog implements Closeable {
    static final String TASK_HEADER = "batch,epoch,step,kernel,target,task,worker,first,last,start_ns,end_ns";
    static final String WORKER_HEADER = "worker,fatigue,time_used_ns,time_idle_ns";

    private Path path; 

    public SchedulingLog(Path path) throws IOException {
        this.path = path; 
        Files.write(path, (TASK_HEADER + "\n").getBytes(StandardCharsets.UTF_8));
    }

    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks) {
        for(KernelTask t: tasks){
            String message = ""+batch+","+epoch+","+step+","+kernel.logName()+","+target+","t.getWorkerId()+","+t.getFirst()+","+t.getLast()+","+task.getStartNs()+","+task.getEndNs();
            Files.write(path, (TASK_HEADER + "\n").getBytes(StandardCharsets.UTF_8));
        }
    }

    public void workers(TiredThread[] workers) {
        for(TiredThread[] worker: workers){
            String message = ""+worker.getWorkerId()+","+worker.getFatigue()+","+worker.getTimeUsed() +","+worker.getTimeIdle();
        }
    }

    @Override
    public void close() throws IOException {
        throw new UnsupportedOperationException("Not implemented");
    }
}
