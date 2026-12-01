.. _application:

===========
Application
===========

Overview
========

An **application** represents a processing step in the CARS 3D reconstruction workflow. Each application implements a specific operation, such as resampling, sparse matching, dense matching, triangulation, or rasterization.

Applications are responsible for organizing algorithmic computations, managing input and output data structures, and declaring processing tasks to the Orchestrator.

They generally consume and produce :ref:`CarsDatasets <cars_dataset>`, which represent tiled data structures used to exchange data between processing steps.

The application architecture is designed to separate:

* **Application selection:** identifying and instantiating the appropriate application implementation.
* **Configuration:** validating parameters and applying default values.
* **Processing organization:** preparing output CarsDatasets and organizing computations into tasks.
* **Algorithm execution:** performing the actual processing on individual data tiles.
* **Task orchestration:** delegating task execution and output management to the Orchestrator.

This separation allows applications to remain independent of the underlying execution backend, whether computations are performed sequentially or in parallel.

The main components of this architecture are:

* ``Application``: the factory responsible for registering and instantiating applications.
* ``ApplicationTemplate``: the abstract base class defining the common application interface.
* ``ScalingApplicationTemplate``: an extension of the application template for resolution-dependent parameters.
* **Abstract applications**: classes defining the interface and behavior of a specific processing step.
* **Concrete applications**: implementations of an abstract application, providing a particular processing strategy.
* **Algorithmic methods**: when supported by an application, separate implementations of the underlying algorithm.

Not all applications use a separate algorithmic method layer. This additional abstraction is illustrated below with the Dense Matching application.


Application architecture
========================

CARS applications rely on a factory-based architecture combined with class inheritance.

The ``Application`` factory selects the application category, while abstract applications define the processing interface and select the corresponding concrete implementation.

Some applications also provide a separate algorithmic method layer, allowing the processing strategy and the underlying algorithm to be configured independently.

The following diagram illustrates this architecture using Dense Matching as an example.

.. figure:: ../../images/application_concept.png
   :align: center
   :alt: CARS application architecture
   :width: 90%

   Overview of the CARS application factory, class hierarchy, and algorithmic method layer.

.. note::

   ``ScalingApplicationTemplate`` is shown to illustrate an alternative specialization of ``ApplicationTemplate`` for applications requiring resolution-dependent parameter scaling. It is not part of the Dense Matching inheritance hierarchy and is not instantiated or used by ``BasicDenseMatchingApplication``, which inherits from ``AbstractDenseMatchingApplication`` through ``ApplicationTemplate``.

The factory, application, and method layers have distinct responsibilities:

* The **factory layer** identifies the requested processing step.
* The **application layer** organizes the processing workflow, including tile management and task creation.
* The **method layer**, when present, performs the algorithmic computation on the provided data.

For example, the Dense Matching application uses ``BasicDenseMatchingApplication`` to organize tiled processing and ``PandoraMethod`` to compute disparity maps.

This architecture allows different algorithms to be integrated without requiring major changes to the surrounding application or pipeline.


Application registration and instantiation
==========================================

Application factory
-------------------

The ``Application`` class acts as a factory for all registered CARS applications.

Each application category is registered using the ``@Application.register()`` decorator, which associates an application name with its corresponding abstract class.

For example, Dense Matching is registered as follows:

.. code-block:: python

    @Application.register("dense_matching")
    class AbstractDenseMatchingApplication(
        ApplicationTemplate, metaclass=ABCMeta
    ):
        ...

The decorator adds the application to the ``Application.available_applications`` registry.

Applications can then be instantiated through the factory:

.. code-block:: python

    from cars.applications.application import Application

    dense_matching_app = Application(
        "dense_matching",
        cfg={
            "application": "basic",
            "method": "pandora_census_sgm_default",
        },
    )

The factory retrieves the registered application class and instantiates it using the provided configuration.

Internally, ``Application.create_app()`` is responsible for this selection.

If the registered class inherits from ``ScalingApplicationTemplate``, the factory also passes a ``scaling_coeff`` argument to its constructor.

Concrete application selection
------------------------------

An abstract application can provide several concrete implementations, each defining a different processing strategy.

For Dense Matching, concrete implementations inherit from ``AbstractDenseMatchingApplication`` and are registered using the ``short_name`` class argument.

For example:

.. code-block:: python

    class BasicDenseMatchingApplication(
        AbstractDenseMatchingApplication,
        short_name=["basic"],
    ):
        ...

The ``__init_subclass__()`` mechanism automatically registers the implementation in ``AbstractDenseMatchingApplication.available_applications``.

The ``application`` configuration parameter selects the implementation to instantiate.

For example:

.. code-block:: yaml

    applications:
      dense_matching:
        application: basic

If no implementation is explicitly specified, the default implementation is selected.

For Dense Matching, the default implementation is ``basic``.

Algorithmic method selection
----------------------------

Some applications provide an additional level of abstraction to separate processing organization from algorithm execution.

Dense Matching uses ``AbstractDenseMatchingMethod`` to define the interface of its low-level matching algorithms.

Methods are registered through their ``short_name``, similarly to concrete application implementations.

For example:

.. code-block:: python

    class PandoraMethod(
        AbstractDenseMatchingMethod,
        short_name=[
            "pandora_custom",
            "pandora_census_sgm_default",
            "pandora_auto",
            # Additional Pandora presets are also registered.
        ],
    ):
        ...

The ``method`` configuration parameter selects the algorithmic method:

.. code-block:: yaml

    applications:
      dense_matching:
        application: basic
        method: pandora_census_sgm_default

In this example:

* ``dense_matching`` selects the application category.
* ``basic`` selects the application implementation.
* ``pandora_census_sgm_default`` selects the matching method.

The application implementation is responsible for organizing the tiled computations, while the selected method performs the actual disparity estimation.

This separation makes it possible to introduce new algorithmic methods independently of the application-level task management.


Application configuration
=========================

Each application defines its own configuration parameters, default values, and validation rules.

Application configuration is handled during initialization, before the processing tasks are created.

The ``ApplicationTemplate`` class defines the common configuration interface through the ``check_conf()`` method.

The initialization mechanism follows this principle:

.. code-block:: python

    class ApplicationTemplate(metaclass=ABCMeta):

        def __init__(self, conf=None):
            self.used_config = self.check_conf(conf)

        @abstractmethod
        def check_conf(self, conf):
            ...

The ``check_conf()`` method is implemented by concrete applications and is responsible for:

* Defining default parameter values.
* Merging defaults with user-provided parameters.
* Validating parameter types and accepted values.
* Checking consistency between related parameters.
* Returning the effective configuration.

The validated configuration is stored in ``self.used_config`` and can be retrieved through ``get_conf()``.

For Dense Matching, the configuration is divided into two logical groups:

* **Application parameters**, controlling task organization, tile sizes, disparity range management, and intermediate data saving.
* **Method parameters**, controlling the selected matching algorithm and its associated processing options.

For example:

.. code-block:: yaml

    applications:
      dense_matching:
        # Application implementation
        application: basic

        # Algorithmic method
        method: pandora_census_sgm_default

        # Application parameters
        min_epi_tile_size: 300
        max_epi_tile_size: 1500
        save_intermediate_data: false

        # Method parameters
        use_cross_validation: fast
        denoise_disparity_map: false

The Dense Matching implementation combines the application configuration with the configuration of the selected method.

The effective configuration contains the validated parameters and the default values required by both components.

.. note::

   The configuration examples illustrate the separation between application-level and method-level parameters.

   Refer to the dedicated application configuration documentation for the complete list of supported options.


Application execution
=====================

The ``run()`` method is the main entry point of an application.

It defines how input data is transformed into output data by organizing processing operations and declaring tasks.

In most applications, ``run()`` does not directly perform the computationally intensive algorithm on the complete input dataset.

Instead, it prepares the output data structures and creates individual tasks that can be executed by the Orchestrator.

The main execution steps are:

1. Retrieve or initialize the Orchestrator.
2. Create the output CarsDatasets.
3. Prepare the output metadata and tiling information.
4. Register the outputs that must be saved.
5. Retrieve the information required to associate computed tiles with their output CarsDatasets.
6. Declare processing tasks for the required tiles.
7. Return the output CarsDatasets.

The following sections illustrate these steps using ``BasicDenseMatchingApplication``.

The examples are simplified excerpts of its implementation. Some algorithm-specific parameters and additional outputs are omitted to focus on the application architecture.

Dense Matching execution
------------------------

The Dense Matching application receives tiled epipolar images and produces a tiled disparity map.

The ``run()`` interface of ``BasicDenseMatchingApplication`` is defined as follows:

.. code-block:: python

    def run(
        self,
        epipolar_images_left,
        epipolar_images_right,
        local_tile_optimal_size_fun,
        orchestrator=None,
        pair_folder=None,
        pair_key="PAIR_0",
        disp_range_grid=None,
        compute_disparity_masks=False,
        margins_to_keep=0,
        texture_bands=None,
        classif_bands_to_mask=None,
    ):
        ...

The two epipolar image inputs are CarsDatasets containing the left and right rectified images.

Other parameters provide the information required for processing, including disparity ranges, tile size optimization, and output management.

The Orchestrator manages the execution backend and the registration of output datasets.

When no Orchestrator is provided, the current Dense Matching implementation creates a local sequential Orchestrator.

The ``run()`` method then prepares its output CarsDataset and declares the corresponding processing tasks.


Creating the output CarsDataset
-------------------------------

The application first creates the data structure that will contain the results of the processing step.

A ``CarsDataset`` represents a tiled collection of data, together with its tiling geometry and associated metadata.

In Dense Matching, the output CarsDataset is initialized from the left epipolar image CarsDataset.

.. code-block:: python

    epipolar_disparity_map = cars_dataset.CarsDataset(
        "arrays",
        name="dense_matching_" + pair_key,
    )

    epipolar_disparity_map.create_empty_copy(
        epipolar_images_left
    )

    epipolar_disparity_map.overlaps = (
        format_transformation.reduce_overlap(
            epipolar_disparity_map.overlaps,
            margins_to_keep,
        )
    )

    epipolar_disparity_map.attributes.update(
        epipolar_images_left.attributes
    )

The ``create_empty_copy()`` method initializes an empty CarsDataset using the tiling structure of an existing one.

It allows the application to preserve the spatial organization of the input data while preparing a separate container for the results.

The output overlaps are then adjusted according to the margins that must be retained after dense matching.

Finally, the relevant metadata is propagated from the input CarsDataset.

At this stage, the output CarsDataset does not yet contain the computed disparity maps.

Its tiles will be populated with task objects during the task creation step.

.. note::

   Each application is responsible for ensuring that its output tiling, overlaps, and metadata remain consistent with the generated data.

   The output geometry does not necessarily have to be identical to the input geometry.


Output registration
-------------------

The Orchestrator provides mechanisms for registering CarsDatasets and managing their computed results.

Applications can declare which outputs must be saved and retrieve the information required to associate computed tiles with the corresponding CarsDataset.

Registering outputs for saving
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Applications can register output files through ``add_to_save_lists()``.

For example, Dense Matching registers its disparity map when intermediate data saving is enabled:

.. code-block:: python

    if self.save_intermediate_data:
        self.orchestrator.add_to_save_lists(
            os.path.join(pair_folder, "epi_disp.tif"),
            cst_disp.MAP,
            epipolar_disparity_map,
            cars_ds_name="epi_disp",
            nodata=-9999,
        )

The arguments specify:

* The destination file path.
* The data variable to extract from the computed tiles.
* The CarsDataset containing the output tiles.
* Additional saving options, such as the output name and NoData value.

This operation registers the output with the Orchestrator. It does not immediately write the resulting raster.

The actual saving is handled later, as the corresponding tiles become available.

Applications may register several output variables associated with the same CarsDataset.

Retrieving saving information
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The application then retrieves the information required to identify its output CarsDataset.

.. code-block:: python

    [saving_info] = self.orchestrator.get_saving_infos(
        [epipolar_disparity_map]
    )

This information allows the Orchestrator to associate computed tile results with the correct CarsDataset.

Before creating a task for a specific tile, the application updates this information with the tile position.

.. code-block:: python

    tile_saving_info = ocht.update_saving_infos(
        saving_info,
        row=row,
        col=col,
    )

The updated information is passed to the task and attached to the resulting data.

.. important::

   Saving information is not limited to writing output files.

   It is also used by the Orchestrator to identify and manage computed tiles, independently of whether intermediate products are explicitly saved.


Task creation
-------------

Once the output CarsDataset has been initialized and registered, the application declares the processing tasks.

CARS applications generally divide computations into independent tasks operating on individual tiles.

The application iterates over the output CarsDataset and creates a task for each tile that must be processed.

In Dense Matching, the computation requires corresponding left and right epipolar image tiles.

The following simplified example illustrates the task creation mechanism:

.. code-block:: python

    # Prepare the disparity range grid for the workers
    broadcasted_disp_range_grid = (
        self.orchestrator.cluster.scatter(
            CarsDict(disp_range_grid)
        )
    )

    # Declare a task for each valid tile
    for row in range(epipolar_disparity_map.shape[0]):
        for col in range(epipolar_disparity_map.shape[1]):

            # Skip tiles outside the processing region
            if (
                epipolar_images_left[row, col] is None
                or epipolar_images_right[row, col] is None
            ):
                continue

            # Associate saving information with the tile
            tile_saving_info = ocht.update_saving_infos(
                saving_info,
                row=row,
                col=col,
            )

            # Declare the computation
            epipolar_disparity_map[row, col] = (
                self.orchestrator.cluster.create_task(
                    basic_dense_matching_wrapper
                )(
                    self.dense_matching_method,
                    epipolar_images_left[row, col],
                    epipolar_images_right[row, col],
                    broadcasted_disp_range_grid,
                    saving_info=tile_saving_info,
                    left_overlaps=(
                        cars_dataset.overlap_array_to_dict(
                            epipolar_disparity_map.overlaps[
                                row, col
                            ]
                        )
                    ),
                )
            )

The example shows the main operations:

* Retrieve the corresponding input tiles.
* Skip tiles that are not available or do not require processing.
* Associate the output tile with its CarsDataset.
* Declare the computation through the Orchestrator.
* Store the returned task object in the output CarsDataset.

The ``create_task()`` method is provided by the Cluster abstraction, which is accessed through the Orchestrator.

It accepts a callable and returns a wrapper that can be invoked with the task arguments.

For parallel execution backends, this operation creates a deferred computation rather than executing the algorithm immediately.

The returned delayed object represents a computation that will be performed later by the execution backend.

In sequential mode, the callable may be executed immediately, and the resulting data is returned directly.

The application therefore uses the same task declaration interface independently of the configured execution backend.

.. note::

   The actual Dense Matching implementation also determines local disparity ranges, computes tile-specific processing parameters, and forwards additional options to the matching method.

   These details are omitted here to focus on the task declaration mechanism.


Tile processing
---------------

Applications distinguish task declaration from the actual execution of the algorithm.

The ``run()`` method of the application prepares the computation graph, while the callable passed to ``create_task()`` performs the processing of an individual tile.

For Dense Matching, this callable is ``basic_dense_matching_wrapper``.

The wrapper receives the selected matching method along with the input image tiles and the required processing parameters.

It then delegates the computation to the method's ``run()`` function.

The following excerpt illustrates the delegation:

.. code-block:: python

    def basic_dense_matching_wrapper(
        dense_matching_method,
        left_image_object: xr.Dataset,
        right_image_object: xr.Dataset,
        disp_range_grid,
        saving_info=None,
        compute_disparity_masks=False,
        crop_with_range=None,
        left_overlaps=None,
        margins_to_keep=0,
        texture_bands=None,
        classif_bands_to_mask=None,
        used_band="b0",
    ):
        return dense_matching_method.run(
            left_image_object,
            right_image_object,
            disp_range_grid,
            saving_info,
            compute_disparity_masks,
            crop_with_range,
            left_overlaps,
            margins_to_keep,
            texture_bands,
            classif_bands_to_mask,
            used_band,
        )

Unlike the application-level ``run()`` method, which operates on CarsDatasets, this wrapper manipulates individual tiles.

For array-based CarsDatasets, these tiles are typically represented by ``xarray.Dataset`` objects.

The selected Dense Matching method performs the algorithmic computation and returns the resulting disparity tile.

For example, ``PandoraMethod`` uses the configured Pandora processing pipeline to compute the disparity map from the left and right epipolar tiles.

The returned dataset contains the computed disparity and associated information, such as validity masks and optional confidence data.

Tile metadata
~~~~~~~~~~~~~

The result must also contain the metadata required for correct output management.

The ``cars_dataset.fill_dataset()`` function is used to attach relevant information to the resulting dataset.

For example, the Pandora implementation uses:

.. code-block:: python

    cars_dataset.fill_dataset(
        disp_dataset,
        saving_info=saving_info,
        window=cars_dataset.get_window_dataset(
            left_image_object
        ),
        profile=cars_dataset.get_profile_rasterio(
            left_image_object
        ),
        attributes={
            cst.CROPPED_DISPARITY_RANGE: is_cropped
        },
        overlaps=left_overlaps,
    )

This information allows CARS to identify the output dataset, locate the tile within the complete image, and correctly handle its spatial metadata.

The tile is then returned to the execution backend.

.. important::

   A tile-processing function receives individual data objects, not the complete CarsDataset.

   This separation allows the same algorithmic computation to be executed independently on different tiles.

Application outputs and deferred execution
------------------------------------------

After declaring the processing tasks, the application returns its output CarsDataset.

For Dense Matching:

.. code-block:: python

    return epipolar_disparity_map

The returned CarsDataset contains the output tiling structure, associated metadata, and the tasks required to generate the disparity tiles.

Depending on the execution backend, its tiles may contain deferred computation objects or already computed data.

For parallel execution, the main processing stages are:

1. The application declares a task for each required tile.
2. The Cluster represents these computations as deferred tasks.
3. The Orchestrator coordinates their execution.
4. The execution backend resolves task dependencies and computes the required tiles.
5. The resulting data becomes available for subsequent processing or output management.
6. Registered outputs can be saved by the Orchestrator.

This execution model allows CARS applications to construct processing chains without requiring every intermediate tile to be immediately computed.

For example, the output of Dense Matching can be passed to Triangulation, which declares additional tasks depending on the disparity results.

The execution backend can then resolve the dependencies between the two processing steps.

.. note::

   The exact behavior of deferred tasks and result materialization depends on the selected execution backend.

   Refer to the Orchestrator documentation for details about task scheduling, dependency management, and result persistence.


Extending CARS applications
===========================

The application architecture allows developers to introduce new processing steps or alternative implementations of existing applications.

Adding a new application
------------------------

To introduce a new processing step, developers must:

1. Create a class inheriting from ``ApplicationTemplate`` or ``ScalingApplicationTemplate``.
2. Register the application using ``@Application.register()``.
3. Implement ``check_conf()`` to validate and normalize the configuration.
4. Implement ``run()`` to organize the processing.
5. Create and populate the output CarsDatasets.
6. Declare computational tasks through the Orchestrator.
7. Return the resulting CarsDatasets.

The following example illustrates the minimal structure of a new application:

.. code-block:: python

    from cars.applications.application import Application
    from cars.applications.application_template import (
        ApplicationTemplate,
    )

    @Application.register("custom_step")
    class CustomStep(ApplicationTemplate):

        def __init__(self, conf=None):
            super().__init__(conf=conf)

        def check_conf(self, conf):
            if conf is None:
                conf = {}

            # Validate parameters and apply defaults.
            return conf

        def run(self, input_data, orchestrator=None):
            # Prepare output CarsDatasets.
            # Register outputs with the Orchestrator.
            # Declare the processing tasks.
            # Return the output CarsDatasets.
            raise NotImplementedError

This example illustrates the required application interface rather than a complete implementation.

The ``run()`` method must be adapted to the data structures and processing requirements of the new application.

Adding a new implementation
---------------------------

When a processing step already exists, it may be preferable to introduce a new implementation rather than create a separate application category.

Concrete implementations inherit from the corresponding abstract application and register their names using ``short_name``.

For applications supporting a separate algorithmic method layer, a new algorithm may instead be integrated by implementing the corresponding method interface.

For example, a new Dense Matching algorithm can be introduced by implementing ``AbstractDenseMatchingMethod`` and registering it with a dedicated ``short_name``.

This allows the new method to reuse the existing application-level mechanisms for tile management, task creation, and output registration.

Choosing the appropriate extension point
----------------------------------------

The extension mechanism depends on the intended change:

* **New processing step:** create a new application.
* **Alternative processing organization:** create a new implementation of an existing abstract application.
* **Alternative algorithm:** implement a new method when the application supports a method abstraction.
* **Different execution backend:** extend the Cluster architecture rather than modifying the applications.

This separation helps maintain reusable components and limits dependencies between algorithmic implementations and execution infrastructure.
