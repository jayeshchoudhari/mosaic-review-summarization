# `vh_utils` Utility Functions Documentation


This document details the utility functions in `src/utils` of the `vi_vh_project v2.0.0` , a project hosted on [GitLab](https://gitlab.com/viator/machine-learning/modeling/templates/vi-vh-project). Each function's purpose, usage, and return values are explained to help you understand and use them effectively.



## Importing Utility Functions

To use the utility functions in your code, you need to import them from the `utils` module. This can be done using the `from <module> import <function>`.

Here's an example of how to import the `is_prod` function:

```python
from utils.push.vh_utils import is_prod
if is_prod():
    pass
```



## Adding Project Specific Utility Functions

If you need to add custom utility functions specific to your project, you can do so by adding them to your python script file, eg.: `project_utils.py`. To keep folder structure organization you can organize your functions in subfolders and create your own subfolder such as `src/utils/helpers` directory.

Here are the steps to add a custom utility function:

1. Define your function in the `project_utils.py` file. For example:

```python
def custom_function():
    # Your code here
```

2. Now, you can import and use your function in other parts of your project like this:

```python
from utils.helpers.project_utils import custom_function
```


## Utils Functions

In this section, utility functions provided in the `vh_utils.py`, and `vh_utils_push.py` files will be explained. These functions are designed to simplify and streamline common tasks in the Valohai projects. 
- [`read_yaml` Function](#read_yaml-function)
- [`Sysconfig` Class](#sysconfig-class)
- [`get_execution_details` Function](#get_execution_details-function)
- [`get_commit_ref` Function](#get_commit_ref-function)
- [`is_prod` Function](#is_prod-function)
- [`get_config` Function](#get_config-function)
- [`upload_metadata` Function](#upload_metadata-function)
- [`create_alias` Function](#create_alias-function)
- [`create_tags` Function](#create_tags-function)
- [`print_memory_usage` Function](#print_memory_usage-function)
- [`date_minus_days` Function](#date_minus_days-function)
- [`today_minus_days` Function](#today_minus_days-function)
- [`convert_python_list_to_sql` Function](#convert_python_list_to_sql-function)
- [`convert_columns_dbdate_to_str` Function](#convert_columns_dbdate_to_str-function)
- [`bq_push` Function](#bq_push-function)

---
---

### `read_yaml` Function

The `read_yaml` function reads a YAML file and returns its contents as a Python dictionary.

#### Parameters:

- `filename` (str): The path to the YAML file.

#### Returns:

- `config` (dict): The contents of the YAML file as a Python dictionary.

#### Usage:

```python
from utils import read_yaml

config = read_yaml("/path/to/your/file.yaml")
print(config)  # Prints the contents of the YAML file
```

--- 

### `Sysconfig` Class

The `Sysconfig` class encapsulates the system configuration files that are automatically generated in each Valohai run. It reads the YAML configuration files and stores them as attributes.
`sysconfig = Sysconfig()`  is already created in the utils file.

#### Attributes:

- `execution`: Contains the data from `/valohai/config/execution.yaml`.
- `parameters`: Contains the data from `/valohai/config/parameters.yaml`.
- `inputs`: Contains the data from `/valohai/config/inputs.yaml`.
- `runtime`: Contains the data from `/valohai/config/runtime.yaml`.

#### Usage:

```python
from utils import sysconfig

print(sysconfig.execution)  # Prints the data from /valohai/config/execution.yaml
```

---

### `get_execution_details` Function

The `get_execution_details` function retrieves the execution details from the Valohai API.

#### Returns:

- `execution_details` (dict): The JSON response containing the execution details.

#### Usage:

```python
from utils import get_execution_details

execution_details = get_execution_details()
```

---

### `get_commit_ref` Function

The `get_commit_ref` function retrieves the commit reference (branch) from the execution details.

#### Returns:

- `commit_ref` (str): The commit reference (branch).

#### Usage:

```python
from utils import get_commit_ref

commit_ref = get_commit_ref()
```

---

### `is_prod` Function

The `is_prod` function checks if the current execution is running on the "main" branch or if the `emergency_prod_override` parameter is set to the current date in "YYYY-MM-DD" format. This is a way to sign off a run as prod.

#### Returns:

- `bool`: True if the execution is running on the main branch or `emergency_prod_override` parameter is the current date.

#### Usage:

```python
from utils import is_prod

is_prod_run = is_prod()
```

#### Example Cases:

1. If the current execution is running on the "main" branch, `is_prod()` will return `True`.
2. If the `emergency_prod_override` parameter is set to the current date, `is_prod()` will return `True`.
3. If the current execution is on any development branch or an ad-hoc execution, and the `emergency_prod_override` parameter is not set to the current date, `is_prod()` will return `False`.

---


### `get_config` Function

The `get_config` function is a helper function to read configuration from a YAML file. It returns a dictionary of parameters that can be accessed by their key. The function checks if the current execution is a production run using the `is_prod` function. If it is a production run, it loads the production configuration; otherwise, it loads the development configuration.

#### Returns:

- `config` (dict): Dictionary of parameters that can be accessed by their key.

#### Usage:

```python
from utils import get_config

config = get_config()
```

---

### `upload_metadata` Function

The `upload_metadata` function uploads metadata to a designated file path.

#### Parameters:

- `source_filename` (str): The name (including file extensions) of the source file that metadata is for.
- `metadata` (dict): The metadata to be uploaded.

#### Usage:

```python
from utils import upload_metadata

upload_metadata("source_file.txt", {"key": "value"})
```

---

### `create_alias` Function

The `create_alias` function creates an alias for a file in Valohai by updating its metadata. It overwrites existing alias.

#### Parameters:

- `filename` (str): The name of the file to be aliased.
- `alias` (str): The alias to be assigned to the file.

#### Usage:

```python
from utils import create_alias

create_alias("df.parquet", "test_data_current")
```

---

### `create_tags` Function

The `create_tags` function creates tags for a file in Valohai by updating its metadata. It overwrites existing tags.

#### Parameters:

- `filename` (str): The name of the file to be tagged.
- `tags` (str or list): Tags to be assigned to the file.

#### Usage:

```python
from utils import create_tags

create_tags("data.csv", ["dev", "dataset"])
create_tags("data.csv", "dev")
```

---

### `print_memory_usage` Function

The `print_memory_usage` function prints the available and used memory in GB.

#### Usage:

```python
from utils import print_memory_usage

print_memory_usage()
```

---

### `date_minus_days` Function

The `date_minus_days` function subtracts a number of days from a given date.

#### Parameters:

- `date_string` (str): The original date in "YYYY-MM-DD" format.
- `days_to_subtract` (int): The number of days to subtract.

#### Returns:

- `new_date_string` (str): The new date in "YYYY-MM-DD" format.

#### Usage:

```python
from utils import date_minus_days

new_date = date_minus_days("2022-01-01", 7)
```

---

### `today_minus_days` Function

The `today_minus_days` function subtracts a number of days from today's date.

#### Parameters:

- `days_to_subtract` (int): The number of days to subtract.

#### Returns:

- `new_date_string` (str): The new date in "YYYY-MM-DD" format.

#### Usage:

```python
from utils import today_minus_days

new_date = today_minus_days(7)
```

---

### `convert_python_list_to_sql` Function

The `convert_python_list_to_sql` function converts a Python list into a string that can be used in a SQL query.

#### Parameters:

- `list` (list): The Python list to convert.

#### Returns:

- `sql_list` (str): The SQL-compatible string.

#### Usage:

```python
from utils import convert_python_list_to_sql

sql_list = convert_python_list_to_sql(["item1", "item2"])
```

---

### `convert_columns_dbdate_to_str` Function

The `convert_columns_dbdate_to_str` function converts the dbdate and "datetime64[ns]" columns in a DataFrame to strings.

#### Parameters:

- `df` (pd.DataFrame): The DataFrame with dbdate columns.

#### Returns:

- `df` (pd.DataFrame): The DataFrame with the dbdate columns converted to strings.

#### Usage:

```python
from utils import convert_columns_dbdate_to_str

df = convert_columns_dbdate_to_str(df)
```

---

### `bq_push` Function

The `bq_push` function is a utility function designed to push data from a pandas DataFrame to a Google BigQuery table. This function is particularly useful when you need to store the results of your data in BigQuery.

#### Parameters:

- `df` (pandas.DataFrame): This is the DataFrame that you want to push to BigQuery.
- `dataset` (str): The name of the BigQuery dataset where the data will be pushed.
- `table_name` (str): The name of the BigQuery table where the data will be pushed.
- `if_exists` (str, optional): This determines the behavior if the destination table already exists. It can be 'replace' (default) or 'append'. If 'replace', the function will replace the existing table with the new data. If 'append', the function will append the new data to the existing table.
- `partition_column` (str, optional): Column to partition the table by.
- `partition_operation` (str, optional): This determines the behavior for partition operation. It can be 'replace' (default) or 'append'.
- `create_latest_view` (bool, optional): Whether to create a view of the latest partition named `<table_name>_latest`.
- `stamp` (bool, optional): Whether to stamp the table on TA Stamp Service.
- `**kwargs`: Additional keyword arguments to be passed to the `push_to_bq` method of the BigQuery client.

#### Raises:

- `ValueError`: If the `STAMPS_SERVICE_TOKEN` environment variable is not defined when `stamp` is True.
- `ValueError`: If the credentials environment variable is not set.

#### How it works:

The function first determines the project and credentials based on the environment (dev or prod) using the `is_prod` function. It then builds a BigQuery client using the `build_bigquery_client` helper function. This client is used to push the DataFrame to the specified BigQuery table.

The `push_to_bq` method of the BigQuery client is used to push the data. This method takes the DataFrame, dataset name, table name, `if_exists` parameter, and any additional keyword arguments.

If the `stamp` parameter is set to True, the function overrides the necessary functions to stamp the table using the TA Stamp Service.

#### Usage:

```python
from vh_utils import bq_push, today_minus_days
import pandas as pd

# Suppose we have a DataFrame df that we want to push to BigQuery
df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})

df["ds"] = today_minus_days(1)

# Push the DataFrame to the 'my_dataset' dataset and 'my_table' table in BigQuery 
# Create stamp for the according day
bq_push(
    df = df,
    dataset = 'my_dataset',
    table_name = 'my_table',
    if_exists="append",
    partition_column="ds",
    partition_operation="replace",
    stamp=True,
)
```
---
