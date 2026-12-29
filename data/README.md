**Please Note**

In order to use the ML model through CLI and automated progression, please ensure that:

    1. Required libraries and packages are installed
    2. The ICS_NAD dataset is downloaded and available in the respective folders


Place the ICS-NAD labelled flow CSV files here:

    data/ics_nad/Dataset/ABB/*.csv
    data/ics_nad/Dataset/Schneider/*.csv
    data/ics_nad/Dataset/Siemens/*.csv

**ICS-NAD:** Zhou et al., Scientific Data (2026), doi:10.1038/s41597-026-06738-x;
data on Science Data Bank, doi:10.57760/sciencedb.25938.

**Benchmarking**

The provided code helps to run the benchmark which is the quickest way to go through the data and model responses. 
run_benchmark.py writes the cached splits to data/icsnad_cache/.



