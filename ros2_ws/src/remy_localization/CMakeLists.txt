cmake_minimum_required(VERSION 3.8)
project(remy_localization)

find_package(ament_cmake REQUIRED)
install(PROGRAMS scripts/estimator_inputs
  DESTINATION lib/${PROJECT_NAME}
  PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE
)

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()

