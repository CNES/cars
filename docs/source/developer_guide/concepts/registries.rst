.. _registries_concept:

==========
Registries
==========

The *registries* tell the :ref:`orchestrator <orchestrator_concept>` what to do with the tiles computed by the :ref:`cluster <cluster_concept>`. 
Each registry stores the list of *CarsDatasets* that applications registered through the ``add_to_*_lists`` functions of the *orchestrator*, with an id associated to each of them, and implements one behavior on the tiles it receives:

* the *Saver Registry* writes the tile in the output file(s) of its *CarsDataset*
* the *Replacer Registry* stores the tile in its *CarsDataset*, replacing the *delayed* object
* the *Compute Registry* only forces the computation: the tile is computed, then discarded
* the *Unseen Registry* is internal and only reserves ids

A *CarsDataset* can be registered in several registries at the same time. For instance, it can be saved to disk and replaced in memory.

All registries share the same interface (``AbstractCarsDatasetRegistry``) and allow the *orchestrator* to:

* Add a new *CarsDataset* to the registry 
* Obtain an ID for a *CarsDataset*
* Find a *CarsDataset* from an ID
* Handle (save, replace, etc) the tiles one by one, as soon as they are received (i.e future by future, related to `dask` terms)

A tile is computed in a worker and comes back to the main process on its own: it must carry the information needed to find its *CarsDataset* and its position in the tiling grid.
This information is called the *saving info*, and is stored in the ``attrs`` of the tile:

.. sourcecode:: python

    tile.attrs["saving_info"] = {
        "cars_ds_key": 3,     # id of the CarsDataset
        "cars_ds_row": 0,     # position of the tile in the tiling grid
        "cars_ds_col": 2,
    }

The *orchestrator* creates and owns one instance of the saver, replacer and compute registries, as well as an ``IdGenerator`` shared by all of them. The registries are recreated after each *breakpoint*.
The ids are given by the ``IdGenerator``, and never reused during the life of an *orchestrator*.

.. tabs::

    .. tab:: Saver Registry

        **Goals**

        The saver registry (``CarsDatasetsRegistrySaver``) writes the computed tiles to disk, tile after tile, as soon as they are received,
        so that the whole output never has to be held in memory.

        **Details**

        A *CarsDataset* is registered in this registry with ``orchestrator.add_to_save_lists``:

        .. sourcecode:: python

            orchestrator.add_to_save_lists(
                file_name, tag, cars_ds,
            )

        The main parameters are:

        * ``file_name``: output raster file for ``arrays`` datasets, output **folder** for ``points`` datasets.
        * ``tag``: name of the variable of the tile (key of the ``xarray.Dataset``) written in this file.
        * ``cars_ds``: the *CarsDataset* to register.

        Additional parameters may be passed to indicate the data type, nodata value, etc. of the output file.

        ``add_to_save_lists`` can be called several times with the same *CarsDataset* and different ``(file_name, tag)`` pairs:
        one *CarsDataset* can have data be written to several files, each file receiving one variable (tag) of the tile. 
        For example a *CarsDataset* may contain an image's color and a classification, each written to a different file.

        The registry creates a ``SingleCarsDatasetSaver`` the first time a *CarsDataset* is registered, and appends each new file to write to it using ``add_file``.
        This object holds the saving state of one *CarsDataset*: the lists of file names, tags, data types etc, and also the opened file descriptors used to write to the files.

        **How it works**

        For each future computed by the *orchestrator*, it calls ``saver_registry.save``, which finds the ``SingleCarsDatasetSaver`` corresponding to the id of the future's CarsDataset (read from its saving info).
        The registry then calls ``SingleCarsDatasetSaver.save`` which writes the tile's data according to the ``dataset_type`` of the *CarsDataset*:

        * ``arrays`` (rasters): when the first tile arrives, a rasterio descriptor is created for each file whose tag is present in the tile.
          Then, for each file, the window of the tile is written through the descriptor. If a tag is absent from the tile, a warning is logged (unless the data is optional).
        * ``points`` (point clouds): when the first tile arrives, the output folder is created. Each tile is then written as a separate file of this folder,
          named after the order of arrival of the tile.
        * ``dict``: not supported, an error is logged.

        At the end of computation, the *orchestrator* calls ``cleanup`` to close all the opened descriptors.

    .. tab:: Replacer Registry

        **Goals**

        The replacer registry (``CarsDatasetRegistryReplacer``) puts each computed tile into the *CarsDataset* that declared it:
        the *delayed* object at ``cars_ds[row, col]`` is overwritten by the computed tile, becoming the actual usable data, in memory.
        After a *breakpoint*, the application can then use the computed data directly in the main process (for example to create global statistics).

        **Details**

        A *CarsDataset* is registered in this registry with ``orchestrator.add_to_replace_lists``:

        .. sourcecode:: python

            orchestrator.add_to_replace_lists(cars_ds)

        The only required parameter is the *CarsDataset* to register.

        The registry wraps the *CarsDataset* in a ``SingleCarsDatasetReplacer`` the first time it is registered, along with its id.
        Unlike the saver registry, no file or output option is needed: the destination of the tile is the *CarsDataset* itself.

        .. warning::

            All the replaced tiles are kept in memory. This registry should only be used for small data that must imperatively be kept in memory.

        **How it works**

        For each future computed by the *orchestrator*, it calls ``replacer_registry.replace``, which finds the ``SingleCarsDatasetReplacer`` corresponding to the id of the
        future's *CarsDataset* and the position of the tile (both from its saving info) and executes ``cars_ds[row, col] = tile``.
        A tile that does not belong to a registered *CarsDataset* is ignored.

        If some tiles could not be computed, even after a retry, the *orchestrator* calls ``replace_lasting_jobs``: every tile of the registered *CarsDatasets* that is still a *delayed* object is set to ``None``,
        so that the pipeline never uses a *delayed* object as if it were data.

    .. tab:: Compute Registry

        **Goals**

        The compute registry (``CarsDatasetRegistryCompute``) forces the computation of tasks whose result does not have to be saved or kept by the *orchestrator*.
        The tasks are run because their *delayed* objects are submitted to the *cluster*, and the resulting tiles are then discarded.
        It can be used for tasks that write their own output from the workers. An example of this is the Triangulation application, that saves points clouds in CSV/LAZ format directly from the workers, managing the files by itself.

        **Details**

        A *CarsDataset* is registered in this registry with ``orchestrator.add_to_compute_lists``:

        .. sourcecode:: python

            orchestrator.add_to_compute_lists(cars_ds)

        The only required parameter is the *CarsDataset* to register.

        The registry stores the registered *CarsDatasets* and their ids in two lists. Unlike the saver and replacer registries,
        it has no per-dataset object (such as ``SingleCarsDatasetSaver``), since there is nothing to configure for a dataset.

        **How it works**

        When a *breakpoint* is reached, the *orchestrator* collects the *delayed* objects of the *CarsDatasets* of the saver, replacer and compute registries,
        and submits them to the *cluster*. The compute registry only takes part in this step, as the resulting tiles are to be discarded.

    .. tab:: Unseen Registry

        **Goals**

        The unseen registry (``CarsDatasetRegistryUnseen``) is an internal registry: it is never used by the *orchestrator* itself.
        Its purpose is to reserve the id of a *CarsDataset* that an application needs before registering it.

        **Details**

        When creating the tasks of a *CarsDataset*, an application must pass the *saving info* (which contains the id of the *CarsDataset*) to each task.
        This id is requested with ``orchestrator.get_saving_infos``, which can be done before the *CarsDataset* is registered in the saver, replacer or compute registry.

        The ``IdGenerator`` owns the unseen registry, and creates it when the *orchestrator* is instantiated.

        **How it works**

        ``orchestrator.get_saving_infos([cars_ds])`` calls ``IdGenerator.get_saving_infos``, which registers the *CarsDataset* in the unseen registry (``add_cars_ds_to_unseen``) and returns ``{"cars_ds_key": id}``.
        To find the id, the ``IdGenerator`` (``get_new_id``) asks every registry whether the *CarsDataset* is already known, and returns its id if so. Otherwise, it returns a new integer and increments its counter.

        When the *CarsDataset* is later registered in another registry, ``get_new_id`` finds it in the unseen registry and returns the same id.

        The unseen registry's datasets are not collected when a *breakpoint* is reached, so a *CarsDataset* known only to the unseen registry is not computed.

From the Orchestrator
---------------------

1. Upon instantiating an *orchestrator* with a configuration file :

.. sourcecode:: python

    # calls __init__
    with orchestrator.Orchestrator(orchestrator_conf=conf) as orchestrator:


The *Cluster* and *Registries* are created

.. sourcecode:: python

    def __init__(self, distributed_conf=None):
        [...]
        self.cluster = AbstractCluster(
            orchestrator_conf,
            self.out_dir,
            self.log_dir,
            launch_worker=self.launch_worker,
        )
        self.id_generator = id_gen.IdGenerator()
        self.cars_ds_savers_registry = saver_registry.CarsDatasetsRegistrySaver(self.id_generator)
        self.cars_ds_replacer_registry = replacer_registry.CarsDatasetRegistryReplacer(self.id_generator)
        self.cars_ds_compute_registry = compute_registry.CarsDatasetRegistryCompute(self.id_generator)


2. The *orchestrator* is then used in every applications. They may add *CarsDatasets* to save, replace or compute lists, and get saving infos for their *CarsDatasets*.

.. sourcecode:: python

    def add_to_save_lists(self, file_name, tag, [...]):
        [...]

    def add_to_replace_lists(self, cars_ds, [...]):
        [...]

    def add_to_compute_lists(self, cars_ds, [...]):
        [...]


3. The *orchestrator* can also be used to obtain a *CarsDataset*'s ID and saving information :

.. sourcecode:: python

    def get_saving_infos(self, cars_ds_list):
        """
        Get saving infos of given cars datasets

        :param cars_ds_list: list of cars datasets
        :type cars_ds_list: list[CarsDataset]

        :return : list of saving infos
        :rtype: list[dict]
        """

        saving_infos = []

        for cars_ds in cars_ds_list:
            saving_infos.append(self.id_generator.get_saving_infos(cars_ds))

        return saving_infos

4. At the end of a pipeline, the `__exit__` function is called automatically. 
It calls `breakpoint`, which then calls `compute_futures`, which, finally,
computes all `delayed` needed to save the *CarsDatasets* present in the registries by
using the `cluster.start_tasks` function that returns `future` objects.

Each registry is then called to handle the `future` objects, and the cluster is cleaned up.

.. sourcecode:: python

    def compute_futures(self, only_remaining_delayed=None):
        [...]
        if only_remaining_delayed is None:
            # aggregate delayed from savers, replacers and compute registries
            delayed_objects = flatten_object(
                self.cars_ds_savers_registry.get_cars_datasets_list()
                + self.cars_ds_replacer_registry.get_cars_datasets_list()
                + self.cars_ds_compute_registry.get_cars_datasets_list(),
                self.cluster.get_delayed_type(),
            )
        else:
            delayed_objects = only_remaining_delayed
         
        [...]
        # get future objects
        future_objects = self.cluster.start_tasks(delayed_objects)

        [...]
        for future_obj in self.cluster.future_iterator(
            future_objects, timeout=self.task_timeout
        ):
            [...]
            # the tile is considered as failed if the future's result is None
            if future_obj is not None:
                # save and replace tiles in the registries if they are registered
                self.cars_ds_savers_registry.save(future_obj)
                self.cars_ds_replacer_registry.replace(future_obj)

        [...]
        # tile retry functionality: if some tiles have failed, retry them once
        remaining_tiles = self.achievement_tracker.get_remaining_tiles()
        if len(remaining_tiles) > 0:
            if only_remaining_delayed is None:
                # Recursive call to retry failed tiles once
                [...]
                self.compute_futures(only_remaining_delayed=remaining_tiles)
            else:
                # Some tiles failed twice in a row
                [...]
                # using the replacer registry, replace the remaining delayed objects with None
                self.cars_ds_replacer_registry.replace_lasting_jobs(
                    self.cluster.get_delayed_type()
                )
