.. _dtm_generation_app:

DTM generation
==============

**Name**: ``dtm_generation``

Generate a DTM from the DSM using Bulldozer when the ``dtm`` output product
is requested.

.. list-table:: Configuration
    :header-rows: 1

    * - Name
      - Description
      - Type
      - Default value
      - Required
    * - method
      - DTM generation method
      - str
      - bulldozer
      - No
    * - save_intermediate_data
      - Save intermediate files
      - bool
      - False
      - No

.. include-cars-config:: ../../example_configs/configuration/applications_dtm_generation
