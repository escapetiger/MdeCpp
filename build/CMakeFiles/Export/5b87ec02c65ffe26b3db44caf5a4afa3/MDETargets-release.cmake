#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "mde" for configuration "Release"
set_property(TARGET mde APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(mde PROPERTIES
  IMPORTED_LINK_INTERFACE_LANGUAGES_RELEASE "CUDA"
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libmde.a"
  )

list(APPEND _cmake_import_check_targets mde )
list(APPEND _cmake_import_check_files_for_mde "${_IMPORT_PREFIX}/lib/libmde.a" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
