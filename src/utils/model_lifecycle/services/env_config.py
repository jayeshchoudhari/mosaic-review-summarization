import valohai
import logging

from model_lifecycle_helpers.utils.internals.config_operations import read_defaults
from model_life_cycle_client.models.deployment_environment import DeploymentEnvironment

logging.getLogger().setLevel(logging.INFO)

def get_oidc_config() -> dict:
    """
    Retrieves the OIDC configuration for the Model Life Cycle Services (MLCS) environment.
    The OIDC configuration is mandatory for authentication and authorization 
    in the MLCS environment.
    Returns:
        dict: A dictionary containing the OIDC configuration parameters.
    """

    try:
        # Read MLCS environment from Valohai parameters
        mlcs_env = valohai.parameters("mlcs_env").value

        if mlcs_env is None:
            raise ValueError("MLCS environment is not set. Please provide a valid 'mlcs_env' as Valohai parameter.")
        
        # Fetch default configuration from model_lifecycle_helpers
        config = read_defaults()

        
        logging.info(f">>> [{mlcs_env}] Retrieving OIDC configuration...")
        
        oidc_config = config['model_life_cycle_services'][mlcs_env]['oidc']

        return oidc_config
    except Exception as e:
        logging.error(f">>> Error retrieving OIDC configuration for MLCS environment '{mlcs_env}'")
        logging.error(f">>> {e}")
        raise e


def get_mlcs_endpoint() -> str:
    """
    Retrieves the endpoint URL for the Model Life Cycle Services (MLCS) environment.
    The endpoint URL is used to interact with the MLCS API for various operations.
    Returns:
        str: The endpoint URL for the MLCS environment.
    """
    
    try:
        # Read MLCS environment from Valohai parameters
        mlcs_env = valohai.parameters("mlcs_env").value

        if mlcs_env is None:
            raise ValueError("MLCS environment is not set. Please provide a valid 'mlcs_env' as Valohai parameter.")
        
        # Fetch default configuration from model_lifecycle_helpers
        config = read_defaults()
    
        logging.info(f">>> [{mlcs_env}] Retrieving endpoint url...")

        mlcs_endpoint = config['model_life_cycle_services'][mlcs_env]['endpoint']
        
        return mlcs_endpoint
    
    except Exception as e:
        logging.error(f">>> Error retrieving MLCS endpoint for environment '{mlcs_env}'")
        logging.error(f">>> {e}")
        raise e


def get_deployment_env():
    try:
        # Read MLCS environment from Valohai parameters
        mlcs_env = valohai.parameters("mlcs_env").value
        logging.info(f">>> [{mlcs_env}] Retrieving MLCS DeploymentEnvironment...")

        if mlcs_env == 'sbx':
            return DeploymentEnvironment.SBX

        elif mlcs_env == 'prd':
            return DeploymentEnvironment.PRD

        else:
            raise ValueError("""
            MLCS environment is not set. 
            Please provide a valid 'mlcs_env' as Valohai parameter.
            Supported values are 'sbx' or 'prd'.
            """)
    
    except Exception as e:
        logging.error(f">>> Error retrieving MLCS deployment environment '{mlcs_env}'")
        logging.error(f">>> {e}")
        raise e