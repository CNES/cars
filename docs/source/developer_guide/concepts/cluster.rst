.. _cluster_concept:

=======
Cluster
=======

The cluster is the component managing access to all the threads available to CARS for its calculations.

It is the execution backend of the :ref:`orchestrator <orchestrator_concept>`, and the only component that knows how tasks are created, scheduled, run and collected.
Applications and pipelines only use the abstract interface (``AbstractCluster``), so the same code runs on any backend.

The cluster is created by the *orchestrator*, and the backend is selected by the ``mode`` key of the orchestrator configuration (see :ref:`orchestrator`).
``AbstractCluster`` instantiates and returns an instance of the subclass registered for the requested ``mode``, with the *multiprocessing* mode used if none is given.

The life of a task goes through the following steps:

1. An application declares a task with ``orchestrator.cluster.create_task``, which returns a *delayed* object. Tasks can depend on each other by passing *delayed* objects as arguments of other tasks,
   which implicitly builds a task graph.
2. When the *orchestrator* reaches a *breakpoint*, it submits the final *delayed* objects with ``cluster.start_tasks``. The tasks they depend on are found recursively. This returns *future* objects.
3. The *orchestrator* iterates on the computed results with ``cluster.future_iterator``, in order of completion, and gives each tile to the registries for further actions.

Every task is wrapped so that its duration, memory and CPU usage are profiled, and so that its logs are written in the log directory of the workers.

.. sourcecode:: python

    class AbstractCluster(metaclass=ABCMeta):
        
        [...]

        @abstractmethod
        def create_task(self, func, nout=1):
            """
            Create task

            :param func: function
            :param nout: number of outputs
            """

        @abstractmethod
        def start_tasks(self, task_list):
            """
            Start all tasks

            :param task_list: task list
            """

        @abstractmethod
        def future_iterator(self, future_list):
            """
            Iterator, iterating on computed futures

            :param future_list: future_list list
            """


The main functions are:

* `create_task` to declare a task to the cluster. It returns a `delayed` object.
* `start_tasks` to compute each task that has been declared.
* `future_iterator`: iterate over the `future` objects

There are 3 plugins, each one representing a mode:

.. toctree::
   :hidden:
   :maxdepth: 1

   cluster_mp
   cluster_sequential

* :ref:`mp / multiprocessing <cluster_mp_concept>` : this mode is the most widely used and is the default mode.

* :ref:`sequential <cluster_sequential_concept>` : in this mode, only the main process is used. This mode is mainly used for debugging and testing.

* `dask` and its variants (this mode has been mostly abandoned in favor of the `mp` mode, but it is still available in the codebase)
    
    * local_dask
    * pbs_dask
    * slurm_dask

From the Orchestrator
---------------------

1. Upon instantiating an *orchestrator* with a configuration file, it creates its *cluster* from the ``mode`` of the configuration, and reads the validated configuration back from it:

.. sourcecode:: python

    def __init__(self, [...], orchestrator_conf=None, [...]):
        [...]
        self.cluster = AbstractCluster(
            orchestrator_conf,
            self.out_dir,
            self.log_dir,
            launch_worker=self.launch_worker,
        )
        self.conf = self.cluster.get_conf()
        self.task_timeout = self.conf.get("task_timeout", 600)

If ``launch_worker`` is ``False``, the cluster is only configured and no worker is started.


2. The *orchestrator* is then used in every application. Applications declare their tasks directly through ``orchestrator.cluster.create_task``,
which takes the function to run and the number of outputs ``nout``, and returns a function to call with the arguments of the task.
It returns one *delayed* object per output, which the application stores in the tile of its *CarsDataset*.
Applications also register their *CarsDataset* with the *orchestrator*, and pass the *saving info* of the tile as an argument of the task (see :ref:`registries_concept`).

.. sourcecode:: python

    # in an application
    self.orchestrator.add_to_save_lists(file_name, tag, cars_ds)
    [saving_info] = self.orchestrator.get_saving_infos([cars_ds])

    for row in range(cars_ds.shape[0]):
        for col in range(cars_ds.shape[1]):
            full_saving_info = ocht.update_saving_infos(saving_info, row=row, col=col)
            cars_ds[row, col] = self.orchestrator.cluster.create_task(
                my_tile_wrapper, nout=1
            )(
                other_arguments,
                full_saving_info,
            )

Nothing is computed at this point (except in *sequential* mode): the task is only recorded by the cluster.
The arguments can be plain values, or *delayed* objects returned by other tasks, which creates a dependency between them.

.. note::

    Applications can call ``orchestrator.breakpoint()`` when they need the computed data before going on.
    The *orchestrator* then runs steps 3 and 4 for everything declared so far.


3. When a *breakpoint* is reached (or at the end of the pipeline when ``__exit__`` is called), ``compute_futures`` collects the *delayed* objects of all registries.
It uses ``cluster.get_delayed_type`` to find, among the tiles of the *CarsDatasets*, the ones that are *delayed* objects, and submits them with ``cluster.start_tasks``.

.. sourcecode:: python

    def compute_futures(self, [...]):
        [...]
        delayed_objects = flatten_object(
            self.cars_ds_savers_registry.get_cars_datasets_list()
            + self.cars_ds_replacer_registry.get_cars_datasets_list()
            + self.cars_ds_compute_registry.get_cars_datasets_list(),
            self.cluster.get_delayed_type(),
        )
        [...]
        future_objects = self.cluster.start_tasks(delayed_objects)

The tasks are at this point started, but not necessarily completed if the cluster operates asynchronously.

4. The *orchestrator* then iterates on the results with ``cluster.future_iterator``, which yields the computed tiles in order of completion.
Each tile is handed to the registries (see :ref:`registries_concept`). If no task is completed within ``task_timeout`` seconds, the iterator raises a ``TimeoutError``.

.. sourcecode:: python

    for future_obj in self.cluster.future_iterator(
        future_objects, timeout=self.task_timeout
    ):
        [...]
        self.cars_ds_savers_registry.save(future_obj)
        self.cars_ds_replacer_registry.replace(future_obj)

Tiles that were not computed are retried once: the *orchestrator* resets its cluster with ``reset_cluster``, and calls ``compute_futures`` again with the remaining *delayed* objects.
If they fail again, the pipeline goes on without them.

.. sourcecode:: python

    def reset_cluster(self):
        data_to_propagate = self.cluster.data_to_propagate

        if self.launch_worker:
            self.cluster.cleanup(keep_shared_dir=True)
        self.cluster = AbstractCluster(
            self.orchestrator_conf,
            self.out_dir,
            self.log_dir,
            launch_worker=self.launch_worker,
            data_to_propagate=data_to_propagate,
        )

An exception raised by a task is different: it is raised by the iterator and propagated by the *breakpoint*.


5. At the end of the pipeline, ``__exit__`` calls ``breakpoint`` one last time, then ``cleanup``, which stops the workers and removes the temporary files:

.. sourcecode:: python

    def cleanup(self):
        if self.launch_worker:
            self.cluster.cleanup()
        [...]
