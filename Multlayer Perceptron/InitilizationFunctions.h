#ifndef InitilizationFunctions
#define InitilizationFunctions
#include <stdlib.h>
#include <math.h>


//An algorithm to initialize weights. Mainly used for ReLU activation function. Parameters are fan-in and fan-out, which are the number of inputs received by each neuron, and the number of neurons in the current layer.
double heInitilization(int fan_in)
{
	//We need the number of inputs received by each neuron, and the number of neurons in the current layer.
	//they are called fan-it and fan-out btw.
	double limit = sqrt(6.0 / fan_in);
	//now we are going to generate weights in this limit.

	// we want it to be between 0 and 1 then multiply with limit
	double weight = (double)rand() / (double)RAND_MAX * limit; //now its between 0 and limit. how do we make it negative? bro i dont care
	if ((int)rand % 2 == 0)
	{
		weight *= -1; //ta da problem solved, definitely not efficient tho
	}

	return weight;
}

#endif