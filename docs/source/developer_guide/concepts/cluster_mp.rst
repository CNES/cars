.. _cluster_mp_concept:

=======================
Cluster Multiprocessing
=======================

**Goals**


The multiprocessing (MP) cluster is the default cluster of CARS. It distributes the tasks declared by the applications over the cores of a single machine,
and manages the exchange of the *CarsDatasets* data between the tasks.


**Details**

The MP cluster is built upon `Python's multiprocessing`_ module, using the *forkserver* start method by default. A pool of worker processes handles the parallel execution of the tasks.
Each worker process is single-threaded, and only inherits the essential resources: ``cars`` and ``cars.pipelines`` are preloaded in the fork server, so that environment variables and Numba compilations are shared between the workers.

Unlike Dask, ``multiprocessing`` does not provide a task graph scheduler. The MP cluster therefore implements its own, inspired by the Dask approach:
tasks are recorded as *delayed* objects, a graph of dependencies is built, and a scheduler thread submits the tasks to the pool once their inputs are available.

By design, the results are exchanged between the processes through the disk (``dump_to_disk: True``). If specified in the configuration, the data can be exchanged through memory, with degraded performance.


.. _`Python's multiprocessing`: https://docs.python.org/3/library/multiprocessing.html

**How it works**


The main class is ``MultiprocessingCluster``, which inherits from the ``AbstractCluster`` class.

The MP cluster is made of the following components:

* ``MpDelayedTask``: a function call to run, with its args and kwargs (which can contain ``MpDelayed``).
* ``MpDelayed``: one output of an ``MpDelayedTask``, returned by ``create_task``. A task with ``nout`` outputs has ``nout`` ``MpDelayed`` sharing the same ``MpDelayedTask``.
* ``MpJob``: a reference to the output of a submitted task. It replaces ``MpDelayed`` in the arguments of the tasks when the graph is submitted.
* ``MpFutureTask``: a task submitted to the cluster, identified by a unique ``job_id``. It stays in the cluster's ``task_cache`` until its result is set.
* ``MpFuture``: one output of an ``MpFutureTask``, with ``ready``, ``successful``, ``wait`` and ``get``. It is the equivalent of a ``distributed.Future`` in Dask.
* ``MpFutureIterator``: returned by ``future_iterator``, it yields the results as they are completed, blocking until a future is ready or the timeout is reached.
* ``FactorizedObject`` and ``PreviousData``: used to merge tasks (see ``mp_factorizer.factorize_delayed`` below).
* ``WrapperDisk`` and ``WrapperNone``: defines the way data is exchanged between processes (see *Scheduling and execution* below).
* ``MultiprocessingProfiler``: monitoring of the memory and CPU usage of the main process and the workers.

Inspired by the Dask cluster approach, the MP cluster records a list of delayed tasks and factorizes the tasks that can be run sequentially.
Factorization reduces the number of tasks without losing any parallelism. Fewer tasks means fewer dumps on disk, saving time.
Each task whose inputs are available (the intermediate results of the tasks it depends on) is then submitted to the pool of workers.

When a task is completed, its result is saved on disk (or in memory) and the reference to it is passed to the next tasks that need it.
The ``refresh_task_cache`` function, run by a scheduler thread, is the primary control function of the MP cluster.

The execution flow is split in four steps, each shown below as a call sequence.

*1. Task declaration* (main process, called by the applications)

.. code-block:: python

    # called by applications
    create_task(func, nout)(args)
        # called by AbstractCluster, the implementation differs for each cluster
        create_task_wrapped(func, nout)
            # called by the MP cluster, with the logging arguments added to the kwargs
            # any MpDelayed created with this task will register itself using the task's associated_objects list
            MpDelayedTask(logger_func, args, kwargs)
            # returned to the application, fills the CarsDataset(s)
            # if nout > 1, the returned object is a tuple of MpDelayed, one per output
            # applications can then set multiple CarsDataset tiles with the same task, and the MP cluster will only run it once
            # an example of this is the Resampling application, that sets the resampled left and right images with the same task
            nout * MpDelayed(delayed_task, idx)

*2. Task submission* (main process, called by the orchestrator at a breakpoint)

``delayed_list`` is the list of ``MpDelayed`` objects retrieved from the *CarsDatasets* to compute.

.. code-block:: python

    # called by the orchestrator
    start_tasks(delayed_list)
        # avoid modifying the original objects
        deepcopy(delayed_list)
        # recursively factorize the tasks that can be run sequentially
        factorize_delayed(delayed_list)
        # called for each delayed object, creates the MpFuture objects
        # and recursively starts the dependencies
        rec_start(delayed)
            # add a wrapper to func, to either dump the result to disk
            # or return it directly
            modify_delayed_task(wrapper)
            # recursively transform any MpDelayed found in the args and kwargs
            # of func into an MpJob. Those two calls run rec_start on the
            # dependencies of the task, creating the MpFuture objects for
            # the inputs of the current task
            transform_delayed_to_mp_job(delayed_task.args)
            transform_delayed_to_mp_job(delayed_task.kwargs)
            # determine the dependencies of the job (other MpJobs),
            # to know if it can run right away or not
            compute_dependencies(delayed_task)
            # create the MpFutureTask of the current job
            MpFutureTask(self)
            # create a MpFuture for each output of the job,
            # and add them to the task cache
            MpFuture(future_task, idx)
            # add the job to the global queue, which submits it to the
            # scheduler thread dispatching the jobs to the pool of workers
            queue.put((job_id, can_run, func, args, kwargs))
        # mark the end of the batch
        queue.put("END_BATCH")

*3. Scheduling and execution* (scheduler thread and worker processes)

.. code-block:: python

    # executed in a separate thread, this function loops until the cluster is stopped
    # its contents are detailed in the refresh_task_cache section below
    refresh_task_cache()
        
        # the wrappers applied to the function in each worker run in this order:
        disk_wrapper_fun( # or WrapperNone
            logger_func( # sets up the logging environment of the worker
                cars_profile_wrapper( # if func is profiled
                    func
                )
            )
        )
        # results are then returned to the main thread: a path if WrapperDisk is used,
        # or the object itself if WrapperNone is used

*4. Result retrieval* (main process, called by the orchestrator)

.. code-block:: python

    # retrieve the results of the futures in order of completion
    future_iterator(futures)
        # the MpFutureIterator yields the results of the futures in order of completion, loading
        # them from disk if needed, and blocking until a future is ready
        # or the timeout is reached
        MpFutureIterator()

The next section provides further details on each of the functions, offering more insight into interactions and operations.

API detailed functions
======================

..  glossary::

    __init__()

        Cluster allocation. The configuration is validated (``check_conf``), the ``spawn`` start method is forced on Windows.

        The cluster then:

        * creates the data wrapper (``WrapperDisk`` if objects are to be dumped to disk or ``WrapperNone`` if passed through memory)
        * sets the fork server preload and creates the pool of ``nb_workers`` worker processes, each replaced after ``max_tasks_per_worker`` tasks
        * creates the queue and the task cache, then starts the scheduler thread
        * starts the ``MultiprocessingProfiler``


    create_task_wrapped()

        Declare task as **MpDelayed** within the cluster.
        **MpDelayed** are instantiated using the **mp_delayed_builder** wrapper builder.
        The function actually run by the worker is ``cars_logging.logger_func``, which configures the logging of the worker process, then calls the real function, given in the ``log_fun`` keyword argument.
        The returned **MpDelayed** can be used as arguments of other tasks, which creates dependencies.


    start_tasks()

        1. Take a deep copy of the delayed objects, so that factorization and wrapping do not modify the objects of the caller.
        2. Factorize the tasks with **mp_factorizer.factorize_delayed**, if ``factorize_tasks`` is enabled.
        3. Call **rec_start** on each delayed object to add future tasks in the cluster queue.
        4. Put an ``END_BATCH`` marker in the queue, so that the scheduler thread loads the whole batch at once.
        5. Return the list of **MpFuture**.


    mp_factorizer.factorize_delayed()

        Take as input a list of final **MpDelayed** and factorize all the dependent tasks that are *factorizable*.

        A task **t2** of the class **MpDelayedTask** is *factorizable* if :

        1. The task **t2** depends on a single task **t1**

        2. The outputs of **t1** that **t2** uses are not used by any other task in the graph

        If a task **t2** is *factorizable* and depends on a task **t1**, then a new **MpDelayedTask** **t_new** is created with :

        - **t_new**.func = *factorized_fun*
        - **t_new**.args = [**factorized_object**]

        The task **t2** is replaced by the task **t_new**.

        The object **factorized_object** is of the class **FactorizedObject** and contains a list of tasks with all the information needed by *factorized_fun*
        to run the tasks **t1** and **t2** sequentially (functions of tasks **t1** and **t2** and arguments of task **t1**).

        Arguments of **t2** that are **MpDelayed** are replaced by objects **PreviousData** during factorization. Then, during the run of *factorized_fun*, **PreviousData** objects
        will be replaced by output of **t1** and then **t2** will be computed. Thus, the computing of **t_new** = **t1** + **t2** will be treated as a single task by the cluster.

        Factorization is applied recursively: a chain of ``n`` tasks becomes a single task, whose dependencies are those of the first task of the chain, and whose outputs are those of the last one.


    rec_start()

        Register a delayed object and, recursively, the ones it depends on, then create the **MpFuture** objects to retrieve the results.
        A ``memorize`` dictionary prevents a task from being submitted twice.

        For each task:

        1. Apply the data wrapper to the task function (``modify_delayed_task``).
        2. Transform the **MpDelayed** found in args and kwargs (lists, tuples, dictionaries, *CarsDataset* tiles, **FactorizedObject**) into **MpJob**.
        3. Determine the result dependencies of the job (``compute_dependencies``). The task can run right away if it has none.
        4. Create the **MpFutureTask** and append the task to the queue as ``(job_id, can_run, func, args, kwargs)``.
        5. Create the **MpFuture** of the requested output, and additional futures for the other outputs of the same task.


    refresh_task_cache()

        The scheduler of the MP cluster. It is a static method run in a daemon thread started in ``__init__()``, which loops until the cluster is stopped. Its whole state is held in local structures:

        * **wait_list**: jobs not yet submitted to the pool, with their function and arguments
        * **in_progress_list**: jobs submitted to the pool
        * **dependencies_list**: for a job, the jobs it depends on. ``-1`` identifies the initial tasks, which have no dependency
        * **done_task_results**: results of completed jobs, with their status. A result is kept while a pending job or an unconsumed future needs it
        * **job_ids_to_launch_prioritized**: ordered list of jobs ready to be launched

        At most ``2 * nb_workers`` jobs are submitted to the pool at the same time.

        At each refresh:

        1. Sleep, to avoid keeping a core busy.

        2. Load a batch: if the queue is not empty, read all the jobs up to the ``END_BATCH`` marker and fill the **wait_list** and **dependencies_list**.
           Jobs without dependencies are added to the list of jobs to launch.

        3. Check for ready results in **in_progress_list**.
           Add job with ready results to **done_list** and map results with statuses in the **done_task_results**.
           An exception is logged and stored in the case of a failure.

           Update/remove dependency for each completed job.

        4. Search for the next tasks that have a high priority.
           If jobs that have completed are dependencies of tasks in the **wait_list**, move those tasks to the **next_priority_tasks** list.

        5. Remove completed jobs from the **in_progress_list**, and copy their results to the corresponding future (which removes themselves from **task_cache**).

        6. Obtain the lists of **ready_list** and **failed_list** jobs.

        7. Filter tasks from the **next_priority_tasks** based on their presence in the **ready_list**, and place them into the **priority_list**.
           The list of jobs to launch is then rebuilt as **priority_list** + **ready_list** + previous list, without duplicates.

        8. Deal with failed jobs: their future is set to a failure (``Failed depending task``) and they are removed from the **wait_list**.

        9. Launch jobs while fewer than ``2 * nb_workers`` jobs are in progress :

           Replace MpJob in args and kwargs with actual data.
           Launch task with ``pool.apply_async``.
           Remove launched tasks from the **wait_list**.

        10. Clean unused results: a completed result that no job depends on, and that is not in the list of futures being iterated,
            is removed through the wrapper (to delete the disk dump if needed) and from the **done_task_results**.


    get_ready_failed_tasks()

        Retrieve the new ready tasks and failed tasks.
        A waiting job is *ready* when all its dependencies have completed successfully (or it has none), and *failed* when one of its dependencies failed.


    get_tasks_without_deps()

        A static method evaluating a list of tasks that are ready and lack dependencies, excluding those deemed as initial tasks.
        Currently unused in the MP cluster.


    future_iterator()

        Return a **MpFutureIterator**, used by the orchestrator to retrieve the results.
        It yields the results in order of completion: each time a future is ready, the result is loaded through the wrapper (``wrapper.get_obj``)
        and returned as an object (``xarray.Dataset``, ``pandas.DataFrame``, etc.). It is blocking until a future is ready or the timeout is reached.
        It raises a ``TimeoutError`` if no future is completed within the given ``timeout``, and re-raises in the main process the original exception of a failed task.


    get_job_ids_from_futures()

        Obtain a list of job IDs from the future list.


    replace_job_by_data()

        Substitute MpJob instances in lists or dict with their actual data.


    compute_dependencies()

        Compute job result dependencies from args and kw_args.


    log_error_hook()

        A custom Exception hook to manage cluster thread exceptions. If the scheduler thread raises an exception, it is logged and the whole process is killed.


Data exchange between processes
-------------------------------

The way results are transferred between the processes is defined by a wrapper (``mp_wrapper.py``), selected with the ``dump_to_disk`` parameter.

* ``WrapperDisk`` (default): each task function is wrapped by ``disk_wrapper_fun``. The paths received as arguments are replaced by the loaded objects,
  the function is called, and its result is dumped on disk in ``<out_dir>/tmp_save_disk``. Only the path of the dump (or a tuple of paths if the task has several outputs) is returned to the main process.
  Supported objects are ``xarray.Dataset``, ``pandas.DataFrame`` and ``CarsDict``, dumped through the ``CarsDataset`` save functions. Any other type raises a ``TypeError``.
  Objects given to ``scatter`` are pickled in the ``shared`` directory and loaded by each worker receiving the path.
  When a result is no longer needed (confirmation of this is done via dependencies of tasks), its files are deleted.
* ``WrapperNone``: the function is called directly and the results are returned through the standard ``multiprocessing`` mechanisms (pickling), without writing anything on disk. ``scatter`` is not available with this wrapper.


Error handling and timeouts
---------------------------

* A task raising an exception produces a failed result. The tasks depending on it are marked failed without being run. When the iterator reaches a failed future,
  it re-raises the original exception in the main process (from the future's ``get`` function), which aborts the current computation of the orchestrator.
* ``task_timeout``: the iterator raises a ``TimeoutError`` if no future is completed within this duration. The orchestrator then resets the cluster and retries the missing tiles.
* ``per_job_timeout``: maximum time allowed to retrieve the results of a job once ready.


Cleanup and profiling
---------------------

``cleanup`` saves the memory profile, stops the profiler and the scheduler thread, terminates the pool, and cleans the wrapper and the temporary directory.
The ``shared`` directory is kept when the orchestrator resets the cluster (``keep_shared_dir=True``), and removed at the final cleanup.
The memory profiling data is propagated from a cluster to its replacement, so that the memory plot of a run stays continuous.

The ``MultiprocessingProfiler`` samples every 2 seconds the memory and CPU usage of the main process and of each worker, and saves a memory profile plot in ``<log_dir>/profiling``.
A debug message is logged when a worker exceeds ``max_ram_per_worker``.
