#ifndef __SRC_UTILS_TIMER_H
#define __SRC_UTILS_TIMER_H
#include<string>
#include <time.h>
#include <vector>
namespace dlcomm{
class Timer{
public:
  Timer(){ rank =0; value =0.0; }
	Timer(std::string name, int rank);
	void tic();
	void toc();
	void report();
	void reportAll();
	int getNumofEntries();
	std::string getName();
	std::vector<double> getResList();
private:
	std::string name;
	double value;
	int rank;
	struct timespec ts;
	struct timespec te;
	
	std::vector<double> resList;
};
}

#endif
