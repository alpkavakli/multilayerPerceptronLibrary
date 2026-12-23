#ifndef ACTIVATION_FUNCTIONS_H
#define ACTIVATION_FUNCTIONS_H
#include <math.h>
#include "generalMathFunctions.h"
typedef struct {
	double (*forwardReLU)(double x);
	double (*derivativeReLU)(double x);
}ReLU_t;

typedef struct {
	double (*forwardFunc)(double x);
	double (*derivativeFunc)(double x);
}activationFunction_t;


double forwardReLU(double input_x)
{
	if (input_x < 0) return 0;
	return input_x;
}

double derivativeReLU(double input_x)
{
	if (input_x < 0) return 0;
	return 1;
}

double forwardTanh(double input_x)
{
	double res = (pow(EulerNum, input_x) - pow(EulerNum, input_x * -1) ) / (pow(EulerNum, input_x) + pow(EulerNum, input_x * -1));
	return res;
}

double derivativeTanh(double input_x)
{
	double res = 1 - tan(input_x);
}
double forwardLinear(double input_x)
{
	return input_x;
}
double derivativeLinear(double input_x)
{
	return 1;
}

static const activationFunction_t RELU = {
	forwardReLU, derivativeReLU
};

static const activationFunction_t TANH = {
	forwardTanh, derivativeTanh
};

static const activationFunction_t TANH = {
	forwardLinear, derivativeLinear
};

/*static const activationFunction_t SIGMOID = {
	forwardSigmoid, derivativeSigmoid
};*/

static const activationFunction_t NONE = {
	NULL, NULL
};
#endif
