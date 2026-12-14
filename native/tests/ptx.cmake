execute_process(
    COMMAND "${PHP}" "${EMIT}" "${KERNEL}"
    COMMAND "${NATIVE_TEST}" --ptx "${INSTRUCTION}"
    COMMAND_ERROR_IS_FATAL ANY
)
