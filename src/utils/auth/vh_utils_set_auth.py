from auth_helpers.secrets.secret_manager import set_secret

secret_mapping = {
    'VH_API_TOKEN': 'valohai-token',
    'AVR_DSPE_CREDS': 'bq-vrds-prd',
    'AVR_DSPE_DEV_CREDS': 'bq-vrds-dev',
    'STAMPS_SERVICE_TOKEN': 'stamp_service',
}

def init_secrets():
    for env_var_name, secret_alias in secret_mapping.items():
        set_secret(env_var=env_var_name, secret_alias=secret_alias)