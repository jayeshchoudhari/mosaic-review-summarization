import os
import logging
import valohai

from valohai_helpers.src.helpers.data.operations import get_sql
from valohai_helpers.src.helpers.data.bigquery.pull import pull_data
from valohai_helpers.src.helpers.helpers.convert_type import convert_dbdate_columns_to_string
from valohai_helpers.src.helpers.executions.executions import (
    Sysconfig,
    create_alias,
    create_tags,
    ) 

from utils.auth import init_secrets


# Initialize secrets
init_secrets()

logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")

# Set up the system configuration
sysconfig = Sysconfig()

# Get config yaml as dictionary
config = sysconfig.get_config()

# Read SQL and pull data
sql = (
    get_sql('sql/training_data.sql').
    format(look_back_start=config['pull_data']['look_back_start'], 
           look_back_end=config['pull_data']['look_back_end'])
        )

print(sql)

df = pull_data(sql)

# Convert dbdate columns to str
df = convert_dbdate_columns_to_string(df)

# Save file and metadata
save_path = valohai.outputs().path('training_data.parquet')
df.to_parquet(save_path)
create_alias(save_path, 'training_data_current')
create_tags(save_path, 'v1')