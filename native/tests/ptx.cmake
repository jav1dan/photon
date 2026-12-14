execute_process(
    COMMAND "${PHP}" "${EMIT}"
    COMMAND "${NATIVE_TEST}" --ptx
    COMMAND_ERROR_IS_FATAL ANY
)
