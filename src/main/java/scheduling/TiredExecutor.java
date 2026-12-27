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

    public TiredExecutor(int numThreads) {
        workers = new TiredThread[numThreads];
        for (int i = 0; i < numThreads; i++) {
            Random rand = new Random();
            double num = 0.5 + rand.nextDouble();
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
        try{
            while(!tasks.isEmpty() && !failed){
                act(tasks);
                
            }
            handler(tasks);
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
            failed = (taskFailure != null); 
        }
        idle.add(worker); 
        pending++; 
        this.notifyAll();
    }

    public void shutdown() throws InterruptedException {
        for(TiredThread worker: workers){
            worker.shutdown();
        }
    }

    public TiredThread[] getWorkers() {
        return workers; 
    }

    public int getLowestFatigueWorker(){
        int LFI = 0; 
        for(int i = 1; i < workers.length; i++){
            if(workers[i].compareTo(workers[LFI]) < 0){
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
            shutdown();
        }
    }

    public void act(List<Runnable> tasks)throws InterruptedException{
        int lowest;
        synchronized(this){
            while(idle.isEmpty())
                wait();
            if(failed){
               return;
             }
            numOfTasks++;
            lowest = getLowestFatigueWorker();
            removeIdle(lowest);
        }
        try{
            addTask(lowest,tasks.remove(tasks.size() - 1));
        }
        catch(InterruptedException e)
        {
            synchronized(this){
                numOfTasks--;
                idle.add(workers[lowest]);  
                throw e;
            }
        }
    }
}
            


