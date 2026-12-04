// Particle velocity update with a convolutional PML (USE_CPML). Included by ParticleKernel.h after the bounds check.
//
// PML cells use the same update as the interior (density averaged at the staggered node), with each spatial
// derivative D in the direction of a slab replaced by D + psi, psi = b*psi + a*D.
// The nine psi arrays reuse the PML-shell storage of the split-field method:
//   Vx: dSxx/dx -> V_x_x, dSxy/dy -> V_y_x, dSxz/dz -> V_z_x
//   Vy: dSxy/dx -> V_x_y, dSyy/dy -> V_y_y, dSyz/dz -> V_z_y
//   Vz: dSxz/dx -> V_x_z, dSyz/dy -> V_y_z, dSzz/dz -> V_z_z
// psi is only read and written inside the slab of its direction.
// As in the split-field PML, PML cells do not apply sources or update the RMS/peak maps, and the outer
// layer of cells (i=N1-1, j=N2-1, k=N3-1) is not updated.
{
	mexType D1;
	mexType D2;
	mexType D3;
	mexType VNew;
	mexType InvRhoCenter;
	_PT index;
	_PT CurZone;
#if defined(_PR_MAIN)
	mexType accum_x=0.0;
	mexType accum_y=0.0;
	mexType accum_z=0.0;
	mexType value;
	_PT source;
	_PT index2;
#endif
	const int bInPML_I = IsOnPML_I(i)==1;
	const int bInPML_J = IsOnPML_J(j)==1;
	const int bInPML_K = IsOnPML_K(k)==1;
	const int bPML = bInPML_I || bInPML_J || bInPML_K;
	int bActive = bPML ? (i<N1-1 && j<N2-1 && k<N3-1) : 1;
#if !defined(_PR_PML)
	if (bPML) bActive=0;
#endif
#if !defined(_PR_MAIN)
	if (!bPML) bActive=0;
#endif

	for (CurZone=0;CurZone<ZoneCount;CurZone++)
	{
		if (!bActive)
			break;
		index=Ind_MaterialMap(i,j,k);
#if defined(_PR_MAIN)
		if (!bPML)
		{
		#if defined(METAL_REFLECTOR_IN_MATERIALS)
			if (ELD(MaterialMap,index)>=REFLECTOR_MATERIAL_START) // reflector cells are marked in the material map
		#else
			if (EL(ReflectorMask,i,j,k)==1)
		#endif
			{
				bActive=0;
				break;
			}
		}
#endif
		InvRhoCenter=ELD(InvRhoMatH,ELD(MaterialMap,index));

		// Vx
		D1=CPML_DP_I(Sigma_xx);
		D2=CPML_DM_J(Sigma_xy);
		D3=CPML_DM_K(Sigma_xz);
#if defined(_PR_PML)
		if (bPML)
		{
			CPML_STRETCH(D1,V_x_x,bInPML_I,CPML_Bh_I,CPML_Ah_I)
			CPML_STRETCH(D2,V_y_x,bInPML_J,CPML_B_J,CPML_A_J)
			CPML_STRETCH(D3,V_z_x,bInPML_K,CPML_B_K,CPML_A_K)
		}
#endif
		VNew=EL(Vx,i,j,k)+DT*(0.5*(ELD(InvRhoMatH,EL(MaterialMap,i+1,j,k))+InvRhoCenter))*(D1+D2+D3);
		EL(Vx,i,j,k)=VNew;
#if defined(_PR_MAIN)
		accum_x+=VNew;
#endif

		// Vy
		D1=CPML_DP_J(Sigma_yy);
		D2=CPML_DM_I(Sigma_xy);
		D3=CPML_DM_K(Sigma_yz);
#if defined(_PR_PML)
		if (bPML)
		{
			CPML_STRETCH(D1,V_y_y,bInPML_J,CPML_Bh_J,CPML_Ah_J)
			CPML_STRETCH(D2,V_x_y,bInPML_I,CPML_B_I,CPML_A_I)
			CPML_STRETCH(D3,V_z_y,bInPML_K,CPML_B_K,CPML_A_K)
		}
#endif
		VNew=EL(Vy,i,j,k)+DT*(0.5*(ELD(InvRhoMatH,EL(MaterialMap,i,j+1,k))+InvRhoCenter))*(D1+D2+D3);
		EL(Vy,i,j,k)=VNew;
#if defined(_PR_MAIN)
		accum_y+=VNew;
#endif

		// Vz
		D1=CPML_DP_K(Sigma_zz);
		D2=CPML_DM_I(Sigma_xz);
		D3=CPML_DM_J(Sigma_yz);
#if defined(_PR_PML)
		if (bPML)
		{
			CPML_STRETCH(D1,V_z_z,bInPML_K,CPML_Bh_K,CPML_Ah_K)
			CPML_STRETCH(D2,V_x_z,bInPML_I,CPML_B_I,CPML_A_I)
			CPML_STRETCH(D3,V_y_z,bInPML_J,CPML_B_J,CPML_A_J)
		}
#endif
		VNew=EL(Vz,i,j,k)+DT*(0.5*(ELD(InvRhoMatH,EL(MaterialMap,i,j,k+1))+InvRhoCenter))*(D1+D2+D3);
		EL(Vz,i,j,k)=VNew;
#if defined(_PR_MAIN)
		accum_z+=VNew;
#endif

#if defined(_PR_MAIN)
		if (!bPML && (nStep < LengthSource) && TypeSource<2) //Source is particle displacement
		{
			index=IndN1N2N3(i,j,k,0);
			source=ELD(SourceMap,index);
			if (source>0)
			{
				source--; //need to use C index
				value=ELD(SourceFunctions,source*LengthSource+nStep);
				if (TypeSource==0)
				{
					EL(Vx,i,j,k)+=value*ELD(Ox,index);
					EL(Vy,i,j,k)+=value*ELD(Oy,index);
					EL(Vz,i,j,k)+=value*ELD(Oz,index);
				}
				else
				{
					EL(Vx,i,j,k)=value*ELD(Ox,index);
					EL(Vy,i,j,k)=value*ELD(Oy,index);
					EL(Vz,i,j,k)=value*ELD(Oz,index);
				}
			}
		}
#endif
	}

#if defined(_PR_MAIN)
	if (bActive && !bPML)
	{
		if (ZoneCount>1)
		{
			accum_x/=ZoneCount;
			accum_y/=ZoneCount;
			accum_z/=ZoneCount;
		}
		CurZone=0;
		index=IndN1N2N3(i,j,k,0);
		index2=N1*N2*N3;
		if ((SelRMSorPeak & SEL_RMS) && (nStep>=SensorStart*SensorSubSampling)) //RMS was selected, and it is always at the location 0 of dim 5
		{
			if (IS_Vx_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Vx)+=accum_x*accum_x;
			if (IS_Vy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Vy)+=accum_y*accum_y;
			if (IS_Vz_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Vz)+=accum_z*accum_z;
		}
		if ((SelRMSorPeak & SEL_RMS) && (SelRMSorPeak & SEL_PEAK) ) //If both PEAK and RMS were selected we save in the far part of the array
			index+=index2*NumberSelRMSPeakMaps;
		if (SelRMSorPeak & SEL_PEAK)
		{
			if (IS_Vx_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Vx; if (accum_x>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_x; }
			if (IS_Vy_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Vy; if (accum_y>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_y; }
			if (IS_Vz_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Vz; if (accum_z>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_z; }
		}
	}
#endif
}
