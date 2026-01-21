cmake_minimum_required(VERSION 3.15)
project(myapp LANGUAGES CXX)

# Create a library from src
add_library(core
    library/tokenize.cpp
    library/trainer.cpp
    library/utils.cpp
)

# Tell CMake where headers are
target_include_directories(core
    PUBLIC include
)

# Create the executable
add_executable(app
    app/main_train.cpp
)

# Link the library to the app
target_link_libraries(app
    PRIVATE core
)