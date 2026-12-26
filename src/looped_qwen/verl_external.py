"""Import target for verl's ``actor_rollout_ref.model.external_lib``: installs the loop."""

from .verl_plugin import install_from_env

LOOP = install_from_env()
