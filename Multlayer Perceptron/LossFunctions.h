#ifndef LossFunctions
#define LossFunctions
#include <math.h>
#include "generalMathFunctions.h"
/*
Problem	Output				activation					Loss function
Regression					Linear (Identity)			MSE
Regression (outlier varsa)	Linear						MAE / Huber
Binary Classification		Sigmoid	Binary				Cross-Entropy (BCE)
Multi-class Classification	Softmax						Categorical Cross-Entropy (CCE)
Multi-label Classification	Sigmoid (for each otp)		Binary Cross-Entropy (BCE)
SVM Classification			Linear score				Hinge Loss
*/

typedef struct {
	double (*forwardLossFunction)
		(double *trueOtps,
		double *predictedOtps,
		int size);
	double (*DerivativeLossFunction)
		(double trueOtp,
		double predictedOtp,
		int size);
}lossFunction_t;

double MeanSquaredErrorLoss(double *trueOtp, double *predictedOtp, int otpElementSize) //Used in regression, when we are trying to guess a number. Used with linear Activation Func. Also its half MSE actually.
{
	double sum = 0;
	double temp;
	for (int i = 0; i < otpElementSize; i++)
	{
		temp = (predictedOtp[i] - trueOtp[i]);
		sum += temp * temp; 
	}
	if (sum != 0)
	{
		return sum / (otpElementSize * 2.0);
	}
	else
		return 0;
}

double derivativeMSE(double trueOtp, double predictedOtp, int otpElementSize) { //Used in regression, when we are trying to guess a number. Used with linear Activation Func.
	return (predictedOtp - trueOtp) / (double)otpElementSize;
}

double MeanAbsoluteErrorLoss(double *trueOtp, double *predictedOtp, int otpElementSize) //Used in regression, especially if there is an outlier (A really different value than normal) in the dataset
{
	double sum = 0;
	for (int i = 0; i < otpElementSize; i++)
	{
		sum += fabs( predictedOtp[i] - trueOtp[i]);
	}
		return sum / otpElementSize;
} //While MSE punishes big errors more, MAE does them linearly

double derivativeMAE(double trueOtp, double predictedOtp, int otpElementSize) {

	double res = sign(predictedOtp - trueOtp);
	if (res != 0)
		return res / (double)otpElementSize;
	else return res;
}

double BinaryCrossEntropyLoss(double *trueLabel, double *predictedOtp, int size) //Fix, Used in binary classification, otp layer usually has 1 neuron and a sigmoid activation. trueOtp is true label 0 or 1. Now only for 2 elements and size is not used. FIX, fix, Fix.
{
	double predicted = fmax(*predictedOtp, epsilon);
	predicted = (predicted > 1 - epsilon) ? 1 - epsilon : predicted;

	double loss = *trueLabel * log(predicted) + (1 - *trueLabel) * log(1 - predicted); // ylny + (1-y)*ln(1-y) but second ys are predicted prob first y's are true label.
	loss *= -1;
	return loss;
}

double derivativeBCE(double trueLabel, double predictedOtp) { //Derivative of Binary Cross Entropy Loss.
	predictedOtp = fmax(predictedOtp, epsilon);
	predictedOtp = (predictedOtp > 1 - epsilon) ? 1 - epsilon : predictedOtp;
	
	double der = -1.0 * trueLabel / predictedOtp;
	der += (1 - trueLabel) / (1 - predictedOtp);
	return der;
}

double SigmoidBCEBackward(double trueLabel, double predictedOtp) { //Derivative of BCE + Sigmoid, derived from chain rule. Prediction is also post-activation, showed with symbol a.
	return predictedOtp - trueLabel;
}

double CategoricalCrossEntropyLoss(double *trueLabel, double *predictedOtp, int classCount) //Used in multi-class classification, when we have to choose only one from multiple classes. Usually output layers neuron size is same as the class size and it has softmax activation.
{
	double loss = 0;
	for (int i = 0; i < classCount; i++)
	{
		loss += trueLabel[i] * log(fmax(predictedOtp[i], epsilon) );
	}
	loss *= -1;
	return loss;
}

double derivativeCCE(double trueLabel, double predictedOtp)
{
	predictedOtp = fmax(predictedOtp, epsilon); //If we didn't add it and our model made a mistake, we would've been ignoring the mistake if we just set it to 0.
	
	return trueLabel / predictedOtp * -1;
}

double SoftmaxCCEBackwards(double trueLabel, double predictedOtp)
{
	return predictedOtp - trueLabel;
}

double LinearMSEBackwars(double trueLabel, double prediction, int otpNeuronCount)
{
	double grad = (prediction - trueLabel); 
	return  grad / (double) otpNeuronCount;
}

double LinearMAEBackwars(double trueLabel, double prediction, int otpNeuronCount)
{
	int grad = sign(prediction - trueLabel);
	return grad / (double)otpNeuronCount;
}

double SigmoidMSEBackwars(double trueLabel, double prediction, int otpNeuronCount)
{
	double grad;
	grad = (prediction - trueLabel) / (double)otpNeuronCount;
	return grad * prediction * (1 - prediction);
}



#endif