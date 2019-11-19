#include"Timer.h"
#include<iostream>
namespace dlcomm{
	Timer::Timer(std::string _name, int rank =0):name(_name), rank(rank),value(0.0){

	}
	void Timer::tic(){
		clock_gettime(CLOCK_MONOTONIC, &ts);
	}
	void Timer::toc(){
		clock_gettime(CLOCK_MONOTONIC, &te);
		value = (((double)te.tv_sec - (double)ts.tv_sec) + ((double)te.tv_nsec- (double)ts.tv_nsec) / 1000000000.0);
		resList.push_back(value);
		report();
	}
	void Timer::report(){
		std::cout<<"r"<<rank<<":"<<name<<":"<<value<<" sec"<<std::endl;
	}
	void Timer::reportAll(){
		std::cout<<"TODO!"<<std::endl;
	}
}
