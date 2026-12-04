// 2D stress update with a convolutional PML (USE_CPML). Included by StressKernel2D.h after the bounds check.
// Same scheme as StressKernelCPML.h: PML cells use the interior constitutive update (with relaxation) and each
// derivative in the direction of a slab becomes D + psi, psi = b*psi + a*D. The psi arrays reuse the split-field
// storage: dVx/dx -> Sigma_x_xx, dVy/dy -> Sigma_y_yy, dVy/dx -> Sigma_x_xy, dVx/dy -> Sigma_y_xy.
// As in the split-field PML, PML cells do not update Pressure, stress sources or the RMS/peak maps, and the
// outer layer of cells (i=N1-1, j=N2-1) is not updated.
{
	mexType Dx;
	mexType Dy;
	mexType value;
	mexType m1;
	mexType m2;
	mexType m3;
	mexType m4;
	mexType RigidityXY;
	mexType TauShearXY;
	mexType LambdaMiu;
	mexType LambdaMiuComp=0.0;
	mexType dFirstPart;
	mexType dFirstPartForR=0.0;
	mexType Miu;
	mexType MiuComp=0.0;
	mexType OneOverTauSigma;
	mexType NextR;
	mexType SigmaNew;
	mexType ROld;
	mexType accum_xx=0.0;
	mexType accum_yy=0.0;
	mexType accum_p=0.0;
	mexType accum_xy=0.0;
	_PT source;
	_PT bAttenuating;
	_PT index;
	_PT index2;
	_PT MaterialID;
	_PT CurZone;
	const int bInPML_I = IsOnPML_I(i)==1;
	const int bInPML_J = IsOnPML_J(j)==1;
	const int bPML = bInPML_I || bInPML_J;
	const int bActive = bPML ? (i<N1-1 && j<N2-1) : 1;

	for (CurZone=0;CurZone<ZoneCount;CurZone++)
	{
		if (!bActive)
			break;
		index=Ind_MaterialMap(i,j);
		MaterialID=ELD(MaterialMap,index);
		m1=ELD(MiuMatOverH,MaterialID);
		if (i<N1-1)
			m2=ELD(MiuMatOverH,EL(MaterialMap,i+1,j));
		else
			m2=m1;
		if (j<N2-1)
			m3=ELD(MiuMatOverH,EL(MaterialMap,i,j+1));
		else
			m3=m1;
		if (i<N1-1 && j<N2-1 )
			m4=ELD(MiuMatOverH,EL(MaterialMap,i+1,j+1));
		else
			m4 = m1;
		value=m1*m2*m3*m4;
		RigidityXY =value !=0.0 ? 4.0/(1.0/m1+1.0/m2+1.0/m3+1.0/m4):0.0;
		if (value ==0.0)
			TauShearXY = ELD(TauShear,MaterialID);
		else
		{
			m1 = ELD(TauShear,MaterialID);
			if (i<N1-1)
				m2=ELD(TauShear,EL(MaterialMap,i+1,j));
			else
				m2=m1;
			if (j<N2-1)
				m3=ELD(TauShear,EL(MaterialMap,i,j+1));
			else
				m3=m1;
			if (i<N1-1 && j<N2-1 )
				m4=ELD(TauShear,EL(MaterialMap,i+1,j+1));
			else
				m4=m1;
			TauShearXY=0.25*(m1+m2+m3+m4);
		}

		Dx=CPML_DM_I(Vx);
		Dy=CPML_DM_J(Vy);
		if (bPML)
		{
			CPML_STRETCH(Dx,Sigma_x_xx,bInPML_I,CPML_B_I,CPML_A_I)
			CPML_STRETCH(Dy,Sigma_y_yy,bInPML_J,CPML_B_J,CPML_A_J)
		}

		index=Ind_Sigma_xx(i,j);
		if (!bPML)
		{
			EL(Pressure,i,j)+=DT*(Dx+Dy);
			accum_p+=EL(Pressure,i,j);
		}

		LambdaMiu=ELD(LambdaMiuMatOverH,MaterialID)*(1.0+ELD(TauLong,MaterialID));
		Miu=2.0*ELD(MiuMatOverH,MaterialID)*(1.0+ELD(TauShear,MaterialID));
		OneOverTauSigma=ELD(OneOverTauSigma,MaterialID);
		dFirstPart=LambdaMiu*(Dx+Dy);
		bAttenuating=1;

		if (ELD(TauLong,MaterialID)!=0.0 || ELD(TauShear,MaterialID)!=0.0) // We avoid unnecessary calculations if there is no attenuation
		{
			LambdaMiuComp=DT*ELD(LambdaMiuMatOverH,MaterialID)*(ELD(TauLong,MaterialID)*OneOverTauSigma);
			dFirstPartForR=LambdaMiuComp*(Dx+Dy);
			MiuComp=DT*2.0*ELD(MiuMatOverH,MaterialID)*(ELD(TauShear,MaterialID)*OneOverTauSigma);
			ROld=ELD(Rxx,index);
			NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - dFirstPartForR + MiuComp*(Dy))
				  /(1+DT*0.5*OneOverTauSigma);
			SigmaNew=ELD(Sigma_xx,index)+DT*(dFirstPart - Miu*(Dy) + 0.5*(ROld + NextR));
			ELD(Rxx,index)=NextR;
		}
		else
		{
			bAttenuating=0;
			SigmaNew=ELD(Sigma_xx,index)+DT*(dFirstPart - Miu*(Dy));
		}
		ELD(Sigma_xx,index)=SigmaNew;
		accum_xx+=SigmaNew;

		if (bAttenuating==1)
		{
			ROld=ELD(Ryy,index);
			NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - dFirstPartForR + MiuComp*(Dx))
				  /(1+DT*0.5*OneOverTauSigma);
			SigmaNew=ELD(Sigma_yy,index)+DT*(dFirstPart - Miu*(Dx) + 0.5*(ROld + NextR));
			ELD(Ryy,index)=NextR;
		}
		else
			SigmaNew=ELD(Sigma_yy,index)+DT*(dFirstPart - Miu*(Dx));
		ELD(Sigma_yy,index)=SigmaNew;
		accum_yy+=SigmaNew;

		index=Ind_Sigma_xy(i,j);
		if (RigidityXY!=0.0)
		{
			Dx=CPML_DP_I(Vy);
			Dy=CPML_DP_J(Vx);
			if (bPML)
			{
				CPML_STRETCH(Dx,Sigma_x_xy,bInPML_I,CPML_Bh_I,CPML_Ah_I)
				CPML_STRETCH(Dy,Sigma_y_xy,bInPML_J,CPML_Bh_J,CPML_Ah_J)
			}
			Dx+=Dy;
			Miu=RigidityXY*(1.0+TauShearXY);
			if (TauShearXY!=0.0)
			{
				MiuComp=RigidityXY*(TauShearXY*OneOverTauSigma);
				ROld=ELD(Rxy,index);
				NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - DT*MiuComp*Dx)
				  /(1+DT*0.5*OneOverTauSigma);
				SigmaNew=ELD(Sigma_xy,index)+DT*(Miu*Dx + 0.5*(ROld +NextR));
				ELD(Rxy,index)=NextR;
			}
			else
				SigmaNew=ELD(Sigma_xy,index)+DT*(Miu*Dx );
			ELD(Sigma_xy,index)=SigmaNew;
			accum_xy+=SigmaNew;
		}

		if (!bPML && (nStep < LengthSource) && TypeSource>=2) //Source is stress
		{
			index=IndN1N2(i,j,0);
			source=ELD(SourceMap,index);
			if (source>0)
			{
				source--; //need to use C index
				value=ELD(SourceFunctions,source*LengthSource+nStep);
				index=Ind_Sigma_xx(i,j);
				if ((TypeSource-2)==0)
				{
					ELD(Sigma_xx,index)+=value*ELD(Ox,index);
					ELD(Sigma_yy,index)+=value*ELD(Oy,index);
				}
				else
				{
					ELD(Sigma_xx,index)=value*ELD(Ox,index);
					ELD(Sigma_yy,index)=value*ELD(Oy,index);
				}
			}
		}
	}

	if (!bPML)
	{
		accum_xx/=ZoneCount;
		accum_yy/=ZoneCount;
		accum_xy/=ZoneCount;

		CurZone=0;
		index=IndN1N2(i,j,0);
		index2=N1*N2;

		if ((SelRMSorPeak & SEL_RMS) && (nStep>=SensorStart*SensorSubSampling)) //RMS was selected, and it is always at the location 0 of dim 5
		{
			if (IS_Sigmaxx_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxx)+=accum_xx*accum_xx;
			if (IS_Sigmayy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmayy)+=accum_yy*accum_yy;
			if (IS_Pressure_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Pressure)+=accum_p*accum_p;
			if (IS_Sigmaxy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxy)+=accum_xy*accum_xy;
		}
		if ((SelRMSorPeak & SEL_RMS) && (SelRMSorPeak & SEL_PEAK) ) //If both PEAK and RMS were selected we save in the far part of the array
			index+=index2*NumberSelRMSPeakMaps;
		if (SelRMSorPeak & SEL_PEAK)
		{
			if (IS_Sigmaxx_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxx)=accum_xx>ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxx) ? accum_xx: ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxx);
			if (IS_Sigmayy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmayy)=accum_yy>ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmayy) ? accum_yy: ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmayy);
			if (IS_Pressure_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Pressure)=accum_p > ELD(SqrAcc,index+index2*IndexRMSPeak_Pressure) ? accum_p :ELD(SqrAcc,index+index2*IndexRMSPeak_Pressure);
			if (IS_Sigmaxy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxy)=accum_xy>ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxy) ? accum_xy: ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxy);
		}
	}
}
