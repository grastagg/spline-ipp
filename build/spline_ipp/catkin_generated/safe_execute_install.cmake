execute_process(COMMAND "/home/wderekb/March2023/spline-ipp/build/spline_ipp/catkin_generated/python_distutils_install.sh" RESULT_VARIABLE res)

if(NOT res EQUAL 0)
  message(FATAL_ERROR "execute_process(/home/wderekb/March2023/spline-ipp/build/spline_ipp/catkin_generated/python_distutils_install.sh) returned error code ")
endif()
