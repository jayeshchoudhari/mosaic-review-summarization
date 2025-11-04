# vi_vh_goodproject
# https://gitlab.dev.tripadvisor.com/vrds/vi_vh_project
# v1.3.0

import yaml
import os
import json
from datetime import date, datetime, timedelta
import valohai
import requests
import logging
import traceback


def read_yaml(filename):
    """
    Reads a YAML file and returns its contents as a dictionary.

    Parameters:
    - filename (str): The path to the YAML file.

    Returns:
    dict: The contents of the YAML file as a dictionary.
    """
    with open(filename, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config


class Sysconfig:
    """
    Contains all the system config files that are automatically generated in each Valohai run
    """

    def __init__(self):
        self.execution = self.read_config("/valohai/config/execution.yaml")
        self.parameters = self.read_config("/valohai/config/parameters.yaml")
        self.inputs = self.read_config("/valohai/config/inputs.yaml")
        self.runtime = self.read_config("/valohai/config/runtime.yaml")


            

    @staticmethod
    def read_config(path):
        try:
            return read_yaml(path)
        except FileNotFoundError:
            return {}


sysconfig = Sysconfig()


def get_vh_env()-> str:
    """
    Returns the current environment kind set in Valohai.

    Returns:
        str: The environment kind set in Valohai (eg. 'dev' or 'prd').
    """
    try:
        env_kind_accepted_values = ["dev", "prd"]

        if sysconfig.parameters.get("vh_env_kind" , None) in env_kind_accepted_values:
            return sysconfig.parameters.get("vh_env_kind")
        
        if sysconfig.parameters.get("VH_ENV_KIND" , None) in env_kind_accepted_values:
            return sysconfig.parameters.get("VH_ENV_KIND")

        if os.environ.get("vh_env_kind", None) in env_kind_accepted_values:
            return os.environ.get("vh_env_kind")
        
        if os.environ.get("VH_ENV_KIND", None) in env_kind_accepted_values:
            return os.environ.get("VH_ENV_KIND")
    
    except Exception:
        logging.error(
            f"""
            >>> Chech if your Valohai project has 'vh_env_kind' variable set correctly.
            You can set it as env var or as a valohai step parameter in your valohai.yaml file. Either lowercase or uppercase is accepted, eg.: 'vh_env_kind' or 'VH_ENV_KIND'.
            Be aware that it can only accept the following values: {env_kind_accepted_values}
            """
        )
        logging.error(traceback.format_exc())
        raise








def get_execution_details():
    """
    Retrieves the execution details from the Valohai API.

    Returns:
        dict: The JSON response containing the execution details.
    """
    try:
        vh_env_kind = get_vh_env()
        execution_id = sysconfig.execution["valohai.execution-id"]
        auth_token = os.environ.get("VH_API_TOKEN")

        if not auth_token:
            raise ValueError()

        headers = {"Authorization": "Token %s" % auth_token}

        request_url = f"https://valohai.viator-data-platform-{vh_env_kind}.tamg.cloud/api/v0/executions/{execution_id}"

        resp = requests.get(
            request_url,
            headers=headers,
        )
        execution_details = resp.json()

        logging.info(f">>> Execution details retrieved from: {request_url}")

    except (ValueError, KeyError):  # For local runs
        print(
            """
            VH_API_TOKEN environment variable is not defined. 
            If this is a Valohai run, please check if the credentials for the project are missing or if the variable name is different. 
            Contact #vi-ds-ml should you need help with embedding the creds.
            """
        )
        execution_details = None
    return execution_details


def get_commit_ref():
    """
    Retrieves the commit reference(branch) from the execution details.

    Returns:
        str: The commit reference(branch).
    """
    execution_details = get_execution_details()
    if execution_details:
        commit_ref = execution_details["commit"]["ref"]
    else:
        print(
            "Commit reference not found in execution details. Returning None. This will cause the run to be treated as a dev run."
        )
        commit_ref = None
    return commit_ref


def is_prod():
    """
    Checks if the current execution is running on the "main" branch OR
    If emergency_prod_override parameter is set to the current date in YYYY-MM-DD format. This is a way to sign off a run as prod.

    Returns:
        bool: True if the execution is running on the main branch or emergency_prod_override parameter is the current date.

    Example Cases:

    1. If the current execution is running on the "main" branch, `is_prod()` will return `True`.
    2. If the `emergency_prod_override` parameter is set to the current date, `is_prod()` will return `True`.
    3. If the current execution is on any development branch or an ad-hoc execution, and the `emergency_prod_override` parameter is not set to the current date, `is_prod()` will return `False`.
    """

    commit_ref = get_commit_ref()
    emergency_prod_override = sysconfig.parameters.get("emergency_prod_override")
    current_date = today_minus_days(0)
    return commit_ref == "main" or emergency_prod_override == current_date


def get_config():
    """
    Helper function to read config from yaml. Returns a dict.

    Returns:
    dict: Dictionary of parameters that can be accessed by their key.
    """
    if is_prod():
        print(f"{is_prod()=}, loading prod config.")
        filename = "./configs/config.yaml"
    else:
        print(f"{is_prod()=}, loading dev config.")
        filename = "./configs/config_dev.yaml"

    config = read_yaml(filename)
    return config


def upload_metadata(source_filename, metadata):
    """
    Uploads metadata to a designated file path.

    Parameters:
    source_filename (str): The name (including file extensions) of the source file that metadata is for.
    metadata (dict): The metadata to be uploaded.
    """

    def merge_json(json_list):
        merged_json = {}
        for json_data in json_list:
            merged_json.update(json_data)
        return merged_json

    def write_json_to_file(filename, metadata):
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(metadata, file)

    def read_json_from_file(filename):
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as file:
                return json.load(file)
        else:
            return None

    print(
        f"""
        Metadata specified as {metadata=}. 
        Name of the source file is {source_filename=}
        Now processing metadata upload.
        """
    )
    filename = valohai.outputs().path(f"{source_filename}.metadata.json")

    # Reading existing JSON data from the file
    # If the metadata file doesn't exist (i.e. it's the first write of the run for the file), assign {}
    existing_metadata = read_json_from_file(filename) or {}
    if existing_metadata:
        print("Existing metadata file found. Appending metadata")
    else:
        print("Existing metadata file not found. Creating new metadata file")

    # Merging existing data with new data
    print(f"{existing_metadata=}")
    print(f"{metadata=}")
    merged_metadata = merge_json([existing_metadata, metadata])
    print(f"{merged_metadata=}")

    # Writing the merged data back to the file
    write_json_to_file(filename, merged_metadata)

    print(f"Metadata for {source_filename} uploaded")

    return None


def create_alias(filename, alias):
    """
    Creates an alias for a file in Valohai by updating its metadata.
    Overwrites existing alias.

    Parameters:
    - filename (str): The name of the file to be aliased.
    - alias (str): The alias to be assigned to the file.

    Example:
    create_alias("df.parquet", "test")
    """

    upload_metadata(filename, {"valohai.alias": alias})


def create_tags(filename, tags):
    """
    Creates tags for a file in Valohai by updating its metadata.
    Overwrites existing tags.

    Parameters:
    - filename (str): The name of the file to be tagged.
    - tags (str or list): Tags to be assigned to the file.

    Example:
    create_tags("data.csv", ["input", "dataset"])
    create_tags("data.csv", "input")
    """

    if isinstance(tags, str):
        upload_metadata(filename, {"valohai.tags": [tags]})
    else:
        upload_metadata(filename, {"valohai.tags": tags})


def print_memory_usage():
    """ """
    import psutil

    print("Available: {}GB".format(round(psutil.virtual_memory()[1] / 1000000000), ))
    print("Used: {}GB".format(round(psutil.virtual_memory()[3] / 1000000000), ))


def date_minus_days(date_string, days_to_subtract):
    date_format = "%Y-%m-%d"
    date_object = datetime.strptime(date_string, date_format)
    new_date_object = date_object - timedelta(days=days_to_subtract)
    new_date_string = new_date_object.strftime(date_format)
    return new_date_string


def today_minus_days(days_to_subtract):
    today = date.today()
    new_date = today - timedelta(days=days_to_subtract)
    new_date_string = new_date.strftime("%Y-%m-%d")
    return new_date_string


def convert_python_list_to_sql(list):
    sql_list = "("
    for item in list:
        sql_list = sql_list + "'" + str(item) + "', "
    sql_list = sql_list[:-2] + ")"
    return sql_list


def convert_columns_dbdate_to_str(df):
    """
    This function converts the dbdate and "datetime64[ns]" to str.
    Helps to handle date columns are automatically converted to dbdate after using pandas_gbq to save/read as parquet.

    Parameters:
     - df: pd.DataFrame who has dbdate columns
    """
    columns = df.select_dtypes(include=["dbdate", "datetime64[ns]"]).columns.to_list()
    df = df.astype({col: str for col in columns})

    return df
