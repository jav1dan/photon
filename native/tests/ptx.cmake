execute_process(
    COMMAND "${PHP}" "${EMIT}" "${KERNEL}"
    COMMAND "${NATIVE_TEST}" --ptx "${INSTRUCTION}"
    OUTPUT_QUIET
    COMMAND_ERROR_IS_FATAL ANY
)
