# Makefile for simple_speedups project

CXX = g++
CXXFLAGS = -w -std=c++20 -mavx -mavx2 -mfma
LDFLAGS = 

TARGET = speedups
SOURCES = $(wildcard *.cpp)
OBJECTS = $(SOURCES:.cpp=.o)

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(LDFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $<

profiler:
	$(CXX) $(CXXFLAGS) -pg -o $(TARGET)_profiler $(SOURCES)
# 	run the profiler executable to generate the gmon.out file
	./$(TARGET)_profiler
# 	use gprof to analyze the gmon.out file and generate a report
	gprof $(TARGET)_profiler gmon.out > profiler_report.txt

o3:
	$(CXX) $(CXXFLAGS) -O3 -o $(TARGET)_o3 $(SOURCES)
o2:
	$(CXX) $(CXXFLAGS) -O2 -o $(TARGET)_o2 $(SOURCES)
o1:
	$(CXX) $(CXXFLAGS) -O1 -o $(TARGET)_o1 $(SOURCES)
o0:
	$(CXX) $(CXXFLAGS) -O0 -o $(TARGET)_o0 $(SOURCES)

clean:
	rm -f $(OBJECTS) $(TARGET) $(TARGET)_profiler profiler_report.txt $(TARGET)_o3 $(TARGET)_o2 $(TARGET)_o1 $(TARGET)_o0

.PHONY: all clean