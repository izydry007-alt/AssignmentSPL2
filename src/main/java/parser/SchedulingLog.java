package parser;

import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import scheduling.TiredThread;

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

    private Path path; 
    private String tasksMessage; 
    private String workersMessage; 

    public SchedulingLog(Path path) throws IOException {
        this.path = path; 
        Files.write(path, (TASK_HEADER + "\n").getBytes(StandardCharsets.UTF_8));
        tasksMessage = ""; 
        workersMessage = "";
    }

    public void tasks(int batch, int epoch, int step, KernelType kernel, String target, List<KernelTask> tasks){ 
        for(KernelTask task: tasks){
            tasksMessage = tasksMessage + ""+batch+","+epoch+","+step+","+kernel.logName()+","+target+","+task.getWorkerId()+","+task.getFirst()+","+task.getLast()+","+task.getStartNs()+","+task.getEndNs()+"\n";
        }
    }

    public void workers(TiredThread[] workers) {
        for(TiredThread worker: workers){
            workersMessage = ""+worker.getWorkerId()+","+worker.getFatigue()+","+worker.getTimeUsed() +","+worker.getTimeIdle() + "\n";
        }
    }

    @Override
    public void close() throws IOException {
        Files.write(path, (tasksMessage + "\n").getBytes(StandardCharsets.UTF_8));
        Files.write(path, (WORKER_HEADER + "\n").getBytes(StandardCharsets.UTF_8));
        Files.write(path, (workersMessage + "\n").getBytes(StandardCharsets.UTF_8));
        
    }
}
