CXX = g++
DEPFLAGS = -MMD -MP
CXXFLAGS = -O3 -Wall -Wextra -std=c++20 -march=native -pthread -Isrc -DTB_HAVE_THREADS $(DEPFLAGS)
ifeq ($(EMBED_NNUE),1)
CXXFLAGS += -DEMBED_NNUE
endif
ifneq ($(OS),Windows_NT)
LTO ?= 1
endif
ifeq ($(LTO),1)
CXXFLAGS += -flto
endif

SRCS_CPP = $(wildcard src/*.cpp)
SRCS_FATHOM = src/fathom/tbprobe.cpp
OBJS_CPP = $(patsubst src/%.cpp,build/%.o,$(SRCS_CPP))
OBJS_FATHOM = $(patsubst src/fathom/%.cpp,build/fathom/%.o,$(SRCS_FATHOM))
OBJS = $(OBJS_CPP) $(OBJS_FATHOM)
DEPS = $(OBJS:.o=.d)
TARGET = rista.exe

all: build $(TARGET)

build:
	mkdir -p build build/fathom

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(OBJS)

build/%.o: src/%.cpp
	$(CXX) $(CXXFLAGS) -c "$<" -o "$@"

build/fathom/%.o: src/fathom/%.cpp
	$(CXX) $(CXXFLAGS) -c "$<" -o "$@"

-include $(DEPS)

clean:
	rm -rf build $(TARGET)
