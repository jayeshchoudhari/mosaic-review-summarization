import valohai
import pandas as pd

from utils.push import today_minus_days
from utils.push import bq_push
from utils.auth import init_secrets

import os
import logging

# Initialize secrets
init_secrets()


logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")


dataset = valohai.parameters("output_dataset").value
table_name = valohai.parameters("output_table").value

data = pd.read_parquet(valohai.inputs("data_to_push").path())

# prior to pushing the data, we need to add a partition column
data["ds"] = today_minus_days(1)

print(data.head())

bq_push(
    data,
    dataset,
    table_name,
    if_exists="append",
    partition_column="ds",
    partition_operation="replace",
    stamp=False,
)
