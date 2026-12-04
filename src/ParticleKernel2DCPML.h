// 2D particle velocity update with a convolutional PML (USE_CPML). Included by ParticleKernel2D.h after the
// bounds check. Same scheme as ParticleKernelCPML.h: PML cells use the interior update (density averaged at the
// staggered node) and each derivative in the direction of a slab becomes D + psi, psi = b*psi + a*D.
// psi storage: Vx: dSxx/dx -> V_x_x, dSxy/dy -> V_y_x; Vy: dSxy/dx -> V_x_y, dSyy/dy -> V_y_y.
// As in the split-field version, particle sources are applied in every cell, the RMS/peak maps are updated only
// in the interior and the outer layer of cells (i=N1-1, j=N2-1) is not updated.
{
	mexType D1;
	mexType D2;
	mexType VNew;
	mexType InvRhoCenter;
	mexType accum_x=0.0;
	mexType accum_y=0.0;
	mexType value;
	_PT source;
	_PT index;
	_PT index2;
	_PT CurZone;
	const int bInPML_I = IsOnPML_I(i)==1;
	const int bInPML_J = IsOnPML_J(j)==1;
	const int bPML = bInPML_I || bInPML_J;
	const int bActive = bPML ? (i<N1-1 && j<N2-1) : 1;

	for (CurZone=0;CurZone<ZoneCount;CurZone++)
	{
		if (bActive)
		{
			index=Ind_MaterialMap(i,j);
			InvRhoCenter=ELD(InvRhoMatH,ELD(MaterialMap,index));

			// Vx
			D1=CPML_DP_I(Sigma_xx);
			D2=CPML_DM_J(Sigma_xy);
			if (bPML)
			{
				CPML_STRETCH(D1,V_x_x,bInPML_I,CPML_Bh_I,CPML_Ah_I)
				CPML_STRETCH(D2,V_y_x,bInPML_J,CPML_B_J,CPML_A_J)
			}
			VNew=EL(Vx,i,j)+DT*(0.5*(ELD(InvRhoMatH,EL(MaterialMap,i+1,j))+InvRhoCenter))*(D1+D2);
			EL(Vx,i,j)=VNew;
			accum_x+=VNew;

			// Vy
			D1=CPML_DP_J(Sigma_yy);
			D2=CPML_DM_I(Sigma_xy);
			if (bPML)
			{
				CPML_STRETCH(D1,V_y_y,bInPML_J,CPML_Bh_J,CPML_Ah_J)
				CPML_STRETCH(D2,V_x_y,bInPML_I,CPML_B_I,CPML_A_I)
			}
			VNew=EL(Vy,i,j)+DT*(0.5*(ELD(InvRhoMatH,EL(MaterialMap,i,j+1))+InvRhoCenter))*(D1+D2);
			EL(Vy,i,j)=VNew;
			accum_y+=VNew;
		}

		if ((nStep < LengthSource) && TypeSource<2) //Source is particle displacement
		{
			index=IndN1N2(i,j,0);
			source=ELD(SourceMap,index);
			if (source>0)
			{
				source--; //need to use C index
				value=ELD(SourceFunctions,source*LengthSource+nStep);
				if (TypeSource==0)
				{
					EL(Vx,i,j)+=value*ELD(Ox,index);
					EL(Vy,i,j)+=value*ELD(Oy,index);
				}
				else
				{
					EL(Vx,i,j)=value*ELD(Ox,index);
					EL(Vy,i,j)=value*ELD(Oy,index);
				}
			}
		}
	}

	if (!bPML)
	{
		if (ZoneCount>1)
		{
			accum_x/=ZoneCount;
			accum_y/=ZoneCount;
		}
		CurZone=0;
		index=IndN1N2(i,j,0);
		index2=N1*N2;
		if ((SelRMSorPeak & SEL_RMS) && (nStep>=SensorStart*SensorSubSampling)) //RMS was selected, and it is always at the location 0 of dim 5
		{
			if (IS_Vx_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Vx)+=accum_x*accum_x;
			if (IS_Vy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Vy)+=accum_y*accum_y;
		}
		if ((SelRMSorPeak & SEL_RMS) && (SelRMSorPeak & SEL_PEAK) ) //If both PEAK and RMS were selected we save in the far part of the array
			index+=index2*NumberSelRMSPeakMaps;
		if (SelRMSorPeak & SEL_PEAK)
		{
			if (IS_Vx_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Vx)=accum_x > ELD(SqrAcc,index+index2*IndexRMSPeak_Vx) ? accum_x : ELD(SqrAcc,index+index2*IndexRMSPeak_Vx);
			if (IS_Vy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Vy)=accum_y > ELD(SqrAcc,index+index2*IndexRMSPeak_Vy) ? accum_y : ELD(SqrAcc,index+index2*IndexRMSPeak_Vy);
		}
	}
}
