import os
import json

# from auth_helpers.secrets.secret_manager import set_secret
from utils.push.vh_utils import is_prod


def bq_push(
    df,
    dataset,
    table_name,
    if_exists="replace",
    partition_column=None,
    partition_operation="replace",
    create_latest_view=False,
    stamp=False,
    **kwargs,
):
    """
    Helper function to push data to BigQuery.

    Parameters:
    df (pandas.DataFrame): Dataframe to push.
    dataset (str): Dataset the data will be pushed to.
    table_name (str): Table name the data will be pushed to.
    if_exists (str): <replace, append> the behaviour if destination table exists.
    partition_column (str, optional): Column to partition the table by.
    partition_operation (str, optional): <replace, append> the behaviour for partition operation.
    create_latest_view (bool, optional): Whether to create a view of the latest partition.
    stamp (bool, optional): Whether to stamp the table on TA Stamp Service.
    **kwargs: Additional keyword arguments to pass to the BigQuery client.

    Raises:
    ValueError: If the STAMPS_SERVICE_TOKEN environment variable is not defined when stamp is True.
    ValueError: If the credentials environment variable is not set.
    """


    if stamp:
        # Override necesseary functions to stamp the table
        stamping_service_token = os.environ.get("STAMPS_SERVICE_TOKEN")
        if not stamping_service_token:
            raise ValueError(
                "STAMPS_SERVICE_TOKEN environment variable is not defined.\nPlease set stamp=False in the bq_push function call if you do not need to stamp the table.\nContact #vi-ds-ml should you need help with this."
            )
        _override_stamp_auth_function()

    from bq_utils import GoogleCloudCredentials, Client

    def _get_credentials(bucket_id, credentials_env_var):
        # Set GCP credentials with vi-ml-auth-helpers
        from auth_helpers.secrets.secret_manager import set_secret  # type: ignore
        gcp_credentials, gcp_project_id = set_secret(env_var=credentials_env_var, secret_alias=gcp_secret_alias)
        
        # Retrieve the credentials from the environment variable
        credentials_json = json.loads(os.environ.get(credentials_env_var))

        if credentials_json is None:
            raise ValueError(
                f"The {credentials_env_var} environment variable is not set. Please check if the credentials for the project are missing or if the variable name is different."
            )
        return GoogleCloudCredentials(
            credentials_dict=credentials_json, bucket_id=bucket_id
        )



    def build_bigquery_client(bucket_id, credentials_env_var):
        return Client(
            _get_credentials(
                bucket_id=bucket_id, credentials_env_var=credentials_env_var
            ),
            username="username", # dummy username and password to get around the error
            password="password", # dummy username and password to get around the error
        )

    if is_prod():
        credentials_env_var = "AVR_DSPE_CREDS"
        bucket_id = "vrdscommon_temp_avr-dspe"
        gcp_secret_alias = "bq-vrds-prd"
    else:
        credentials_env_var = "AVR_DSPE_DEV_CREDS"
        bucket_id = "vrdscommon_temp_avr-dspe-dev"
        gcp_secret_alias = "bq-vrds-dev"

    

    bq_client = build_bigquery_client(
        bucket_id=bucket_id, credentials_env_var=credentials_env_var
    )

    bq_client.push_to_bq(
        dataframe=df,
        dataset=dataset,
        tablename=table_name,
        if_exists=if_exists,
        partition_column=partition_column,
        create_latest_view=create_latest_view,
        partition_operation=partition_operation,
        stamp=stamp,
        **kwargs,
    )


def _override_stamp_auth_function():
    from bq_utils import internals

    def _authenticate_with_token(self):
        self.auth_token = os.environ.get("STAMPS_SERVICE_TOKEN")

    internals.bq_helper.stamp_service_utils.StampServiceUtils._authenticate = (
        _authenticate_with_token
    )