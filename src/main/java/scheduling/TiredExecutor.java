package scheduling;
import java.util.Random;
import java.util.ArrayList;
import java.util.List;

public class TiredExecutor {
    private final TiredThread[] workers;

    private final List<TiredThread> idle;

    private int pending;
    private volatile boolean failed = false; 
    private int numOfTasks = 0; 
    private volatile Throwable t = null;
    private final Object shutdownLock = new Object(); 
    private boolean isShutdown = false;               

    public TiredExecutor(int numThreads) {
        if (numThreads < 1) {
            throw new IllegalArgumentException("numThreads must be at least 1");
        }
        workers = new TiredThread[numThreads];
        Random rand = new Random();
        for (int i = 0; i < numThreads; i++) {
            
            double num = 0.5 + (1.5 - 0.5) * rand.nextDouble();
            workers[i] = new TiredThread(i, num, this);
        }

        idle = new ArrayList<>(numThreads);
        for (TiredThread worker : workers) {
            idle.add(worker);
        }

        pending = 0;
        for (TiredThread worker : workers) {
            worker.start();
        }
    }

    public void submitAll(List<Runnable> tasks) throws InterruptedException {
        tasks = new ArrayList<>(tasks); 
        t = null;
        try{
            while(!tasks.isEmpty() && !failed){
                act(tasks);
                
            }
            handler(tasks);
            if(t != null){
                failed = false;
                if (t instanceof RuntimeException) {
                    throw (RuntimeException) t;
                }
                if (t instanceof Error) {
                    throw (Error) t;
                }
                throw new RuntimeException(t);
            }
        }
        catch(InterruptedException e){
            failed = true;
            handler(tasks);
            failed = false;
            throw e;
        }
    }

    synchronized void taskCompleted(TiredThread worker, Throwable taskFailure) {
        if(!failed){
            t = taskFailure;
            failed = (taskFailure != null); 
        }
        idle.add(worker); 
        pending++; 
        this.notifyAll();
    }

    public void shutdown() throws InterruptedException {
        synchronized (shutdownLock) {        
            if (isShutdown) {                
                return;                      
            }                                
            isShutdown = true;               
            for(TiredThread worker: workers){
                worker.shutdown();
            }
            for(TiredThread worker: workers){
                worker.join();               
            }
        }                                    
    }

    public TiredThread[] getWorkers() {
        return workers; 
    }

    public int getLowestFatigueWorker(){
        int LFI = 0; 
        for(int i = 1; i < idle.size(); i++){
            if(idle.get(i).compareTo(idle.get(LFI)) < 0){
                LFI = i;
            }
        }
        return LFI;
    }

    public  void addTask(int index, Runnable task) throws InterruptedException{
        workers[index].newTask(task);
    }

    public void removeIdle(int index){
        idle.remove(index);
    }

    public void handler(List<Runnable> tasks) throws InterruptedException{

        synchronized(this){
            while(pending != numOfTasks){
                wait(); 
            }
        }
        if(failed){
            return; 
        }
        if(tasks.isEmpty()){
            return;
        }
    }

    public void act(List<Runnable> tasks)throws InterruptedException{
        int lowest;
        int id;
        synchronized(this){
            while(idle.isEmpty())
                wait();
            if(failed){
               return;
             }
            numOfTasks++;
            lowest = getLowestFatigueWorker();
            id = idle.get(lowest).getWorkerId();
            removeIdle(lowest);
        }
        try{
            addTask(id,tasks.remove(0));
        }
        catch(InterruptedException e)
        {
            synchronized(this){
                numOfTasks--;
                idle.add(workers[id]);  
                throw e;
            }
        }
    }
}
