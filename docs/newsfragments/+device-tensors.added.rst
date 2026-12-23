A C objective can take its points in device memory.
``eindir_objective_eval`` and ``eindir_objective_grad`` accept tensors on the device that the objective's descriptor names in ``tensor_device_type``, or on any device with ``EINDIR_TENSOR_DEVICE_ANY``, and hand them to the callbacks unchanged.
eindir links no device runtime for this.
A callback calls the new ``eindir_set_last_error`` to say why it fails.
``eindir_core_abi_stamp()`` reports ABI minor 3 and the feature bit ``EINDIR_ABI_FEATURE_DEVICE_TENSORS``.
An objective without a descriptor still takes CPU tensors only.
