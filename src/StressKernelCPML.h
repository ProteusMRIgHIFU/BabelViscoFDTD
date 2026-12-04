// Stress update with a convolutional PML (USE_CPML). Included by StressKernel.h after the bounds check.
//
// PML cells use the same constitutive update as the interior (including the relaxation memory variables), with
// each spatial derivative D in the direction of a slab replaced by D + psi, psi = b*psi + a*D.
// The nine psi arrays reuse the PML-shell storage of the split-field method:
//   dVx/dx -> Sigma_x_xx, dVy/dy -> Sigma_y_yy, dVz/dz -> Sigma_z_zz (cell centres)
//   dVy/dx -> Sigma_x_xy, dVx/dy -> Sigma_y_xy, dVz/dx -> Sigma_x_xz, dVx/dz -> Sigma_z_xz,
//   dVz/dy -> Sigma_y_yz, dVy/dz -> Sigma_z_yz (edges)
// psi is only read and written inside the slab of its direction, and the shear psi only where the rigidity is
// not zero, so a fluid PML cell of a single slab moves 1 psi instead of 15 split fields.
// As in the split-field PML, PML cells do not update Pressure, sources or the RMS/peak maps, and the outer
// layer of cells (i=N1-1, j=N2-1, k=N3-1) is not updated.
{
	mexType Dx;
	mexType Dy;
	mexType Dz;
	mexType value;
	mexType m1;
	mexType m2;
	mexType m3;
	mexType m4;
	mexType RigidityXY;
	mexType RigidityXZ;
	mexType RigidityYZ;
	mexType TauShearXY;
	mexType TauShearXZ;
	mexType TauShearYZ;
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
	_PT bAttenuating;
	_PT index;
	_PT MaterialID;
	_PT CurZone;
#if defined(_ST_MAIN)
	mexType accum_xx=0.0;
	mexType accum_yy=0.0;
	mexType accum_zz=0.0;
	mexType accum_p=0.0;
	mexType accum_xy=0.0;
	mexType accum_xz=0.0;
	mexType accum_yz=0.0;
	_PT source;
	_PT index2;
#endif
	const int bInPML_I = IsOnPML_I(i)==1;
	const int bInPML_J = IsOnPML_J(j)==1;
	const int bInPML_K = IsOnPML_K(k)==1;
	const int bPML = bInPML_I || bInPML_J || bInPML_K;
	int bActive = bPML ? (i<N1-1 && j<N2-1 && k<N3-1) : 1;
#if !defined(_ST_PML)
	if (bPML) bActive=0;
#endif
#if !defined(_ST_MAIN)
	if (!bPML) bActive=0;
#endif

	for (CurZone=0;CurZone<ZoneCount;CurZone++)
	{
		if (!bActive)
			break;
		index=Ind_MaterialMap(i,j,k);
		MaterialID=ELD(MaterialMap,index);
#if defined(_ST_MAIN)
		if (!bPML)
		{
		#if defined(METAL_REFLECTOR_IN_MATERIALS)
			if (MaterialID>=REFLECTOR_MATERIAL_START) // reflector cells are marked in the material map
		#else
			if (EL(ReflectorMask,i,j,k)==1)
		#endif
			{
				bActive=0;
				break;
			}
		}
#endif
		{
			_PT MatXp=EL(MaterialMap,i+1,j,k);
			_PT MatYp=EL(MaterialMap,i,j+1,k);
			_PT MatZp=EL(MaterialMap,i,j,k+1);
			_PT MatXYp=EL(MaterialMap,i+1,j+1,k);
			_PT MatXZp=EL(MaterialMap,i+1,j,k+1);
			_PT MatYZp=EL(MaterialMap,i,j+1,k+1);
			mexType MiuC=ELD(MiuMatOverH,MaterialID);
			mexType MiuXp=ELD(MiuMatOverH,MatXp);
			mexType MiuYp=ELD(MiuMatOverH,MatYp);
			mexType MiuZp=ELD(MiuMatOverH,MatZp);
			mexType TauC=ELD(TauShear,MaterialID);
			mexType TauXp=ELD(TauShear,MatXp);
			mexType TauYp=ELD(TauShear,MatYp);
			mexType TauZp=ELD(TauShear,MatZp);

			m1=MiuC;
			m2=MiuXp;
			m3=MiuYp;
			m4=ELD(MiuMatOverH,MatXYp);
			value=m1*m2*m3*m4;
			RigidityXY =value !=0.0 ? 4.0/(1.0/m1+1.0/m2+1.0/m3+1.0/m4):0.0;
			TauShearXY = value!=0.0 ? 0.25*(TauC + TauXp + TauYp + ELD(TauShear,MatXYp)) : TauC;

			m1=MiuC;
			m2=MiuXp;
			m3=MiuZp;
			m4=ELD(MiuMatOverH,MatXZp);
			value=m1*m2*m3*m4;
			RigidityXZ =value !=0.0 ? 4.0/(1.0/m1+1.0/m2+1.0/m3+1.0/m4):0.0;
			TauShearXZ= value!=0.0 ? 0.25*(TauC + TauXp + TauZp + ELD(TauShear,MatXZp)) : TauC;

			m1=MiuC;
			m2=MiuYp;
			m3=MiuZp;
			m4=ELD(MiuMatOverH,MatYZp);
			value=m1*m2*m3*m4;
			RigidityYZ =value !=0.0 ? 4.0/(1.0/m1+1.0/m2+1.0/m3+1.0/m4):0.0;
			TauShearYZ= value!=0.0 ? 0.25*(TauC + TauYp + TauZp + ELD(TauShear,MatYZp)) : TauC;
		}

		Dx=CPML_DM_I(Vx);
		Dy=CPML_DM_J(Vy);
		Dz=CPML_DM_K(Vz);
#if defined(_ST_PML)
		if (bPML)
		{
			CPML_STRETCH(Dx,Sigma_x_xx,bInPML_I,CPML_B_I,CPML_A_I)
			CPML_STRETCH(Dy,Sigma_y_yy,bInPML_J,CPML_B_J,CPML_A_J)
			CPML_STRETCH(Dz,Sigma_z_zz,bInPML_K,CPML_B_K,CPML_A_K)
		}
#endif
		index=Ind_Sigma_xx(i,j,k);
#if defined(_ST_MAIN)
		if (!bPML)
		{
			mexType PressureNew=ELD(Pressure,index)+DT*(Dx+Dy+Dz);
			ELD(Pressure,index)=PressureNew;
			accum_p+=PressureNew;
		}
#endif
		{
		mexType LambdaMiuMat=ELD(LambdaMiuMatOverH,MaterialID);
		mexType MiuMat=ELD(MiuMatOverH,MaterialID);
		mexType TauLongMat=ELD(TauLong,MaterialID);
		mexType TauShearMat=ELD(TauShear,MaterialID);

		LambdaMiu=LambdaMiuMat*(1.0+TauLongMat);
		Miu=2.0*MiuMat*(1.0+TauShearMat);
		OneOverTauSigma=ELD(OneOverTauSigma,MaterialID);
		dFirstPart=LambdaMiu*(Dx+Dy+Dz);
		bAttenuating=1;

		if (TauLongMat!=0.0 || TauShearMat!=0.0)
		{
			LambdaMiuComp=DT*LambdaMiuMat*(TauLongMat*OneOverTauSigma);
			dFirstPartForR=LambdaMiuComp*(Dx+Dy+Dz);
			MiuComp=DT*2.0*MiuMat*(TauShearMat*OneOverTauSigma);
			ROld=ELD(Rxx,index);
			NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - dFirstPartForR + MiuComp*(Dy+Dz))
				  /(1+DT*0.5*OneOverTauSigma);
			SigmaNew=ELD(Sigma_xx,index)+DT*(dFirstPart - Miu*(Dy+Dz) + 0.5*(ROld + NextR));
			ELD(Rxx,index)=NextR;
		}
		else
		{
			bAttenuating=0;
			SigmaNew=ELD(Sigma_xx,index)+DT*(dFirstPart - Miu*(Dy+Dz));
		}
		ELD(Sigma_xx,index)=SigmaNew;
#if defined(_ST_MAIN)
		accum_xx+=SigmaNew;
#endif

		if (bAttenuating==1)
		{
			ROld=ELD(Ryy,index);
			NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - dFirstPartForR + MiuComp*(Dx+Dz))
				  /(1+DT*0.5*OneOverTauSigma);
			SigmaNew=ELD(Sigma_yy,index)+DT*(dFirstPart - Miu*(Dx+Dz) + 0.5*(ROld + NextR));
			ELD(Ryy,index)=NextR;
		}
		else
			SigmaNew=ELD(Sigma_yy,index)+DT*(dFirstPart - Miu*(Dx+Dz));
		ELD(Sigma_yy,index)=SigmaNew;
#if defined(_ST_MAIN)
		accum_yy+=SigmaNew;
#endif

		if (bAttenuating==1)
		{
			ROld=ELD(Rzz,index);
			NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - dFirstPartForR +MiuComp*(Dx+Dy))
				/(1+DT*0.5*OneOverTauSigma);
			SigmaNew=ELD(Sigma_zz,index)+DT*(dFirstPart - Miu*(Dx+Dy) + 0.5*(ROld + NextR));
			ELD(Rzz,index)=NextR;
		}
		else
			SigmaNew=ELD(Sigma_zz,index)+DT*(dFirstPart - Miu*(Dx+Dy));
		ELD(Sigma_zz,index)=SigmaNew;
#if defined(_ST_MAIN)
		accum_zz+=SigmaNew;
#endif

		index=Ind_Sigma_xy(i,j,k);

		if (RigidityXY!=0.0)
		{
			Dx=CPML_DP_I(Vy);
			Dy=CPML_DP_J(Vx);
#if defined(_ST_PML)
			if (bPML)
			{
				CPML_STRETCH(Dx,Sigma_x_xy,bInPML_I,CPML_Bh_I,CPML_Ah_I)
				CPML_STRETCH(Dy,Sigma_y_xy,bInPML_J,CPML_Bh_J,CPML_Ah_J)
			}
#endif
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
#if defined(_ST_MAIN)
			accum_xy+=SigmaNew;
#endif
		}

		if (RigidityXZ!=0.0)
		{
			Dx=CPML_DP_I(Vz);
			Dz=CPML_DP_K(Vx);
#if defined(_ST_PML)
			if (bPML)
			{
				CPML_STRETCH(Dx,Sigma_x_xz,bInPML_I,CPML_Bh_I,CPML_Ah_I)
				CPML_STRETCH(Dz,Sigma_z_xz,bInPML_K,CPML_Bh_K,CPML_Ah_K)
			}
#endif
			Dx+=Dz;
			Miu=RigidityXZ*(1.0+TauShearXZ);
			if (TauShearXZ!=0.0)
			{
				MiuComp=RigidityXZ*(TauShearXZ*OneOverTauSigma);
				ROld=ELD(Rxz,index);
				NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - DT*MiuComp*Dx)
					  /(1+DT*0.5*OneOverTauSigma);
				SigmaNew=ELD(Sigma_xz,index)+DT*(Miu*Dx + 0.5*(ROld +NextR));
				ELD(Rxz,index)=NextR;
			}
			else
				SigmaNew=ELD(Sigma_xz,index)+DT*(Miu*Dx );
			ELD(Sigma_xz,index)=SigmaNew;
#if defined(_ST_MAIN)
			accum_xz+=SigmaNew;
#endif
		}

		if (RigidityYZ!=0.0 )
		{
			Dy=CPML_DP_J(Vz);
			Dz=CPML_DP_K(Vy);
#if defined(_ST_PML)
			if (bPML)
			{
				CPML_STRETCH(Dy,Sigma_y_yz,bInPML_J,CPML_Bh_J,CPML_Ah_J)
				CPML_STRETCH(Dz,Sigma_z_yz,bInPML_K,CPML_Bh_K,CPML_Ah_K)
			}
#endif
			Dy+=Dz;
			Miu=RigidityYZ*(1.0+TauShearYZ);
			if (TauShearYZ!=0)
			{
				MiuComp=RigidityYZ*(TauShearYZ*OneOverTauSigma);
				ROld=ELD(Ryz,index);
				NextR=( (1-DT*0.5*OneOverTauSigma)*ROld - DT*MiuComp*Dy)
					/(1+DT*0.5*OneOverTauSigma);
				SigmaNew=ELD(Sigma_yz,index)+DT*(Miu*Dy + 0.5*(ROld +NextR));
				ELD(Ryz,index)=NextR;
			}
			else
				SigmaNew=ELD(Sigma_yz,index)+DT*(Miu*Dy );
			ELD(Sigma_yz,index)=SigmaNew;
#if defined(_ST_MAIN)
			accum_yz+=SigmaNew;
#endif
		}
		}

#if defined(_ST_MAIN)
		if (!bPML && (nStep < LengthSource) && TypeSource>=2) //Source is stress
		{
			index=IndN1N2N3(i,j,k,0);
			source=ELD(SourceMap,index);
			if (source>0)
			{
				source--; //need to use C index
				value=ELD(SourceFunctions,source*LengthSource+nStep)*ELD(Ox,index); // We use Ox as mechanism to provide weighted arrays
				index=Ind_Sigma_xx(i,j,k);
				if ((TypeSource-2)==0)
				{
					ELD(Sigma_xx,index)+=value;
					ELD(Sigma_yy,index)+=value;
					ELD(Sigma_zz,index)+=value;
				}
				else
				{
					ELD(Sigma_xx,index)=value;
					ELD(Sigma_yy,index)=value;
					ELD(Sigma_zz,index)=value;
				}
			}
		}
#endif
	}

#if defined(_ST_MAIN)
	if (bActive && !bPML)
	{
		accum_xx/=ZoneCount;
		accum_yy/=ZoneCount;
		accum_zz/=ZoneCount;
		accum_xy/=ZoneCount;
		accum_xz/=ZoneCount;
		accum_yz/=ZoneCount;

		CurZone=0;
		index=IndN1N2N3(i,j,k,0);
		index2=N1*N2*N3;

		if ((SelRMSorPeak & SEL_RMS) && (nStep>=SensorStart*SensorSubSampling)) //RMS was selected, and it is always at the location 0 of dim 5
		{
			if (IS_Sigmaxx_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxx)+=accum_xx*accum_xx;
			if (IS_Sigmayy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmayy)+=accum_yy*accum_yy;
			if (IS_Sigmazz_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmazz)+=accum_zz*accum_zz;
			if (IS_Pressure_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Pressure)+=accum_p*accum_p;
			if (IS_Sigmaxy_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxy)+=accum_xy*accum_xy;
			if (IS_Sigmaxz_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmaxz)+=accum_xz*accum_xz;
			if (IS_Sigmayz_SELECTED(SelMapsRMSPeak))
				ELD(SqrAcc,index+index2*IndexRMSPeak_Sigmayz)+=accum_yz*accum_yz;
		}
		if ((SelRMSorPeak & SEL_RMS) && (SelRMSorPeak & SEL_PEAK) ) //If both PEAK and RMS were selected we save in the far part of the array
			index+=index2*NumberSelRMSPeakMaps;
		if (SelRMSorPeak & SEL_PEAK)
		{
			if (IS_Sigmaxx_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Sigmaxx; if (accum_xx>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_xx; }
			if (IS_Sigmayy_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Sigmayy; if (accum_yy>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_yy; }
			if (IS_Sigmazz_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Sigmazz; if (accum_zz>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_zz; }
			if (IS_Pressure_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Pressure; if (accum_p>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_p; }
			if (IS_Sigmaxy_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Sigmaxy; if (accum_xy>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_xy; }
			if (IS_Sigmaxz_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Sigmaxz; if (accum_xz>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_xz; }
			if (IS_Sigmayz_SELECTED(SelMapsRMSPeak))
				{ _PT _iPeak=index+index2*IndexRMSPeak_Sigmayz; if (accum_yz>ELD(SqrAcc,_iPeak)) ELD(SqrAcc,_iPeak)=accum_yz; }
		}
	}
#endif
}
