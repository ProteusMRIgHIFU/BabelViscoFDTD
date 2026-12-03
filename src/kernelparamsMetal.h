#if !defined(METALCOMPUTE) && !defined(MLX)
#define N1 p_CONSTANT_BUFFER_UINT[CInd_N1]
#define N2 p_CONSTANT_BUFFER_UINT[CInd_N2]
#define N3 p_CONSTANT_BUFFER_UINT[CInd_N3]
#define Limit_I_low_PML p_CONSTANT_BUFFER_UINT[CInd_Limit_I_low_PML]
#define Limit_J_low_PML p_CONSTANT_BUFFER_UINT[CInd_Limit_J_low_PML]
#define Limit_K_low_PML p_CONSTANT_BUFFER_UINT[CInd_Limit_K_low_PML]
#define Limit_I_up_PML p_CONSTANT_BUFFER_UINT[CInd_Limit_I_up_PML]
#define Limit_J_up_PML p_CONSTANT_BUFFER_UINT[CInd_Limit_J_up_PML]
#define Limit_K_up_PML p_CONSTANT_BUFFER_UINT[CInd_Limit_K_up_PML]
#define SizeCorrI p_CONSTANT_BUFFER_UINT[CInd_SizeCorrI]
#define SizeCorrJ p_CONSTANT_BUFFER_UINT[CInd_SizeCorrJ]
#define SizeCorrK p_CONSTANT_BUFFER_UINT[CInd_SizeCorrK]
#define PML_Thickness p_CONSTANT_BUFFER_UINT[CInd_PML_Thickness]
#define NumberSources p_CONSTANT_BUFFER_UINT[CInd_NumberSources]
#define LengthSource p_CONSTANT_BUFFER_UINT[CInd_LengthSource]
#define NumberSensors p_CONSTANT_BUFFER_UINT[CInd_NumberSensors]
#define TimeSteps p_CONSTANT_BUFFER_UINT[CInd_TimeSteps]

#define SizePML p_CONSTANT_BUFFER_UINT[CInd_SizePML]
#define SizePMLxp1 p_CONSTANT_BUFFER_UINT[CInd_SizePMLxp1]
#define SizePMLyp1 p_CONSTANT_BUFFER_UINT[CInd_SizePMLyp1]
#define SizePMLzp1 p_CONSTANT_BUFFER_UINT[CInd_SizePMLzp1]
#define SizePMLxp1yp1zp1 p_CONSTANT_BUFFER_UINT[CInd_SizePMLxp1yp1zp1]
#define ZoneCount p_CONSTANT_BUFFER_UINT[CInd_ZoneCount]

#define SelRMSorPeak p_CONSTANT_BUFFER_UINT[CInd_SelRMSorPeak]
#define SelMapsRMSPeak p_CONSTANT_BUFFER_UINT[CInd_SelMapsRMSPeak]
#define IndexRMSPeak_Vx p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Vx]
#define IndexRMSPeak_Vy p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Vy]
#define IndexRMSPeak_Vz p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Vz]
#define IndexRMSPeak_Sigmaxx p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Sigmaxx]
#define IndexRMSPeak_Sigmayy p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Sigmayy]
#define IndexRMSPeak_Sigmazz p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Sigmazz]
#define IndexRMSPeak_Sigmaxy p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Sigmaxy]
#define IndexRMSPeak_Sigmaxz p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Sigmaxz]
#define IndexRMSPeak_Sigmayz p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Sigmayz]
#define IndexRMSPeak_Pressure p_CONSTANT_BUFFER_UINT[CInd_IndexRMSPeak_Pressure]
#define NumberSelRMSPeakMaps p_CONSTANT_BUFFER_UINT[CInd_NumberSelRMSPeakMaps]

#define SelMapsSensors p_CONSTANT_BUFFER_UINT[CInd_SelMapsSensors]
#define IndexSensor_Vx p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Vx]
#define IndexSensor_Vy p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Vy]
#define IndexSensor_Vz p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Vz]
#define IndexSensor_Sigmaxx p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Sigmaxx]
#define IndexSensor_Sigmayy p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Sigmayy]
#define IndexSensor_Sigmazz p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Sigmazz]
#define IndexSensor_Sigmaxy p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Sigmaxy]
#define IndexSensor_Sigmaxz p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Sigmaxz]
#define IndexSensor_Sigmayz p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Sigmayz]
#define IndexSensor_Pressure p_CONSTANT_BUFFER_UINT[CInd_IndexSensor_Pressure]
#define NumberSelSensorMaps p_CONSTANT_BUFFER_UINT[CInd_NumberSelSensorMaps]
#define SensorSubSampling p_CONSTANT_BUFFER_UINT[CInd_SensorSubSampling]
#define SensorStart p_CONSTANT_BUFFER_UINT[CInd_SensorStart]
#define nStep p_CONSTANT_BUFFER_UINT[CInd_nStep]
#define CurrSnap p_CONSTANT_BUFFER_UINT[CInd_CurrSnap]
#define TypeSource p_CONSTANT_BUFFER_UINT[CInd_TypeSource]
#define SelK p_CONSTANT_BUFFER_UINT[CInd_SelK]

#define DT p_CONSTANT_BUFFER_MEX[CInd_DT]
#define InvDXDTplus_pr (p_CONSTANT_BUFFER_MEX + CInd_InvDXDTplus)
#define DXDTminus_pr (p_CONSTANT_BUFFER_MEX + CInd_DXDTminus)
#define InvDXDTplushp_pr (p_CONSTANT_BUFFER_MEX + CInd_InvDXDTplushp)
#define DXDTminushp_pr (p_CONSTANT_BUFFER_MEX + CInd_DXDTminushp)
#else
#define nStep p_CONSTANT_BUFFER_UINT[CInd_nStep]
#define TypeSource p_CONSTANT_BUFFER_UINT[CInd_TypeSource]
#endif

#if defined(METALCOMPUTE)
// Each array is its own Metal buffer. Kernels receive them through three argument buffers grouped by access, as
// Metal limits a kernel to 31 buffer parameters. The host binds each array to the struct entry with the same name,
// reading the order of the [[id(n)]] entries from the kernel source, so these structs are the only place to edit
// when adding an array.
// Storage type of the field arrays (prototype of reduced-precision storage to cut memory traffic).
// The host can define FIELD_STORAGE_HALF or FIELD_STORAGE_BFLOAT16 together with the groups stored in
// reduced precision: STORE_REDUCED_V (Vx,Vy,Vz and their PML split fields), STORE_REDUCED_SIGMA (stresses and
// their PML split fields) and STORE_REDUCED_R (memory variables). Arithmetic is unchanged (mexType): values are
// converted when loaded and rounded when stored. Pressure, SqrAcc and the sensors always stay in mexType.
// Without these definitions every array is mexType and the kernels are the same as before.
// Each group can also have a power-of-two storage scale (V_STORE_SCALE, SIGMA_STORE_SCALE, R_STORE_SCALE,
// stored = value * scale), which keeps values in the range of float16 (the memory variables R are ~1/TauSigma
// times larger than the stresses).
// V_STORE_SR, SIGMA_STORE_SR or R_STORE_SR (1) select stochastic rounding for a group instead of rounding to
// nearest: a pseudo-random offset is added below the kept bits before truncating, so the rounding error has zero
// mean and does not accumulate as a bias over many small updates. The random number hashes the cell index and the
// time step (nStep), so it changes every step and does not depend on the value. It must not depend on the array
// or on the value bits: in fluids Sigma_xx = Sigma_yy = Sigma_zz (also their PML split fields, and Rxx = Ryy = Rzz)
// and nothing restores their difference (no shear), so equal values must round identically; values that differ by
// one float ulp (the compiler can contract the same formula differently for two arrays) must also get the same
// random number. For those groups, k_<array>_pr is a small accessor carrying nStep, as the store operators of an
// element cannot see the index or the step.
#if defined(FIELD_STORAGE_HALF) || defined(FIELD_STORAGE_BFLOAT16)
inline uint field_hash(uint a, uint b)
{
	uint h = a * 0x9E3779B1u ^ b;
	h ^= h >> 16; h *= 0x7FEB352Du;
	h ^= h >> 15; h *= 0x846CA68Bu;
	h ^= h >> 16;
	return h;
}
#if defined(FIELD_STORAGE_HALF)
#define FIELD_BITS half
inline float field_load(half b) { return float(b); }
inline half field_round(float f) { return half(f); }
// float has 13 more mantissa bits than half: exact for the normal range of half, the conversion of the
// truncated value rounds to nearest only for half subnormals (|value| < 6.1e-5)
inline half field_round_sr(float f, uint r)
{
	uint u = (as_type<uint>(f) + (r & 0x1FFFu)) & ~0x1FFFu;
	return half(as_type<float>(u));
}
inline uint field_bits(half b) { return uint(as_type<ushort>(b)); }
#else
// bfloat16 kept as the 16 upper bits of a float (round to nearest even), so it does not need MSL 3.1
#define FIELD_BITS ushort
inline float field_load(ushort b) { return as_type<float>(uint(b) << 16); }
inline ushort field_round(float f) { uint u = as_type<uint>(f); u += 0x7FFFu + ((u >> 16) & 1u); return ushort(u >> 16); }
inline ushort field_round_sr(float f, uint r) { return ushort((as_type<uint>(f) + (r & 0xFFFFu)) >> 16); }
inline uint field_bits(ushort b) { return uint(b); }
#endif
#define DEFINE_FIELD_STORE(_Name, _Scale) \
struct _Name { \
	FIELD_BITS v; \
	inline operator float() const device { return field_load(v) * (1.0f / (_Scale)); } \
	inline void operator=(float f) device { v = field_round(f * (_Scale)); } \
	inline void operator+=(float f) device { v = field_round((field_load(v) * (1.0f / (_Scale)) + f) * (_Scale)); } \
	inline void set_sr(float f, uint r) device { v = field_round_sr(f * (_Scale), r); } \
	inline void add_sr(float f, uint r) device { v = field_round_sr((field_load(v) * (1.0f / (_Scale)) + f) * (_Scale), r); } \
};
// accessor of an array stored with stochastic rounding: element i of step seed rounds with field_hash(i, seed)
template<typename S> struct field_sr_ref {
	device S *p; uint i; uint seed;
	inline operator float() const { return float(p[i]); }
	inline void operator=(float f) const { p[i].set_sr(f, field_hash(i, seed)); }
	inline void operator+=(float f) const { p[i].add_sr(f, field_hash(i, seed)); }
};
template<typename S> struct field_sr_ptr {
	device S *p; uint seed;
	template<typename I> inline field_sr_ref<S> operator[](I i) const { return field_sr_ref<S>{p, uint(i), seed}; }
};
#ifndef V_STORE_SCALE
#define V_STORE_SCALE 1.0f
#endif
#ifndef SIGMA_STORE_SCALE
#define SIGMA_STORE_SCALE 1.0f
#endif
#ifndef R_STORE_SCALE
#define R_STORE_SCALE 1.0f
#endif
#ifndef V_STORE_SR
#define V_STORE_SR 0
#endif
#ifndef SIGMA_STORE_SR
#define SIGMA_STORE_SR 0
#endif
#ifndef R_STORE_SR
#define R_STORE_SR 0
#endif
DEFINE_FIELD_STORE(field_store_v, V_STORE_SCALE)
DEFINE_FIELD_STORE(field_store_sigma, SIGMA_STORE_SCALE)
DEFINE_FIELD_STORE(field_store_r, R_STORE_SCALE)
// a different salt per group, so V and Sigma of the same cell and step do not share their random numbers
#if defined(STORE_REDUCED_V) && V_STORE_SR
#define V_ACCESS(_p) (field_sr_ptr<field_store_v>{_p, uint(nStep) * 3u + 0u})
#endif
#if defined(STORE_REDUCED_SIGMA) && SIGMA_STORE_SR
#define SIGMA_ACCESS(_p) (field_sr_ptr<field_store_sigma>{_p, uint(nStep) * 3u + 1u})
#endif
#if defined(STORE_REDUCED_R) && R_STORE_SR
#define R_ACCESS(_p) (field_sr_ptr<field_store_r>{_p, uint(nStep) * 3u + 2u})
#endif
#if defined(STORE_REDUCED_V)
#define V_STORE_T field_store_v
#endif
#if defined(STORE_REDUCED_SIGMA)
#define SIGMA_STORE_T field_store_sigma
#endif
#if defined(STORE_REDUCED_R)
#define R_STORE_T field_store_r
#endif
#endif
#ifndef V_STORE_T
#define V_STORE_T mexType
#endif
#ifndef V_ACCESS
#define V_ACCESS(_p) (_p)
#endif
#ifndef SIGMA_ACCESS
#define SIGMA_ACCESS(_p) (_p)
#endif
#ifndef R_ACCESS
#define R_ACCESS(_p) (_p)
#endif
#ifndef SIGMA_STORE_T
#define SIGMA_STORE_T mexType
#endif
#ifndef R_STORE_T
#define R_STORE_T mexType
#endif

struct FDTD_ArgsIn { // read only
	const device mexType * LambdaMiuMatOverH [[id(0)]];
	const device mexType * LambdaMatOverH [[id(1)]];
	const device mexType * MiuMatOverH [[id(2)]];
	const device mexType * TauLong [[id(3)]];
	const device mexType * OneOverTauSigma [[id(4)]];
	const device mexType * TauShear [[id(5)]];
	const device mexType * InvRhoMatH [[id(6)]];
	const device mexType * Ox [[id(7)]];
	const device mexType * Oy [[id(8)]];
	const device mexType * Oz [[id(9)]];
	const device mexType * SourceFunctions [[id(10)]];
	const device unsigned int * IndexSensorMap [[id(11)]];
	const device unsigned int * SourceMap [[id(12)]];
	const device unsigned int * MaterialMap [[id(13)]];
	const device unsigned int * ReflectorMask [[id(14)]];
};

struct FDTD_ArgsInOut { // read and write
	device V_STORE_T * V_x_x [[id(0)]];
	device V_STORE_T * V_y_x [[id(1)]];
	device V_STORE_T * V_z_x [[id(2)]];
	device V_STORE_T * V_x_y [[id(3)]];
	device V_STORE_T * V_y_y [[id(4)]];
	device V_STORE_T * V_z_y [[id(5)]];
	device V_STORE_T * V_x_z [[id(6)]];
	device V_STORE_T * V_y_z [[id(7)]];
	device V_STORE_T * V_z_z [[id(8)]];
	device V_STORE_T * Vx [[id(9)]];
	device V_STORE_T * Vy [[id(10)]];
	device V_STORE_T * Vz [[id(11)]];
	device R_STORE_T * Rxx [[id(12)]];
	device R_STORE_T * Ryy [[id(13)]];
	device R_STORE_T * Rzz [[id(14)]];
	device R_STORE_T * Rxy [[id(15)]];
	device R_STORE_T * Rxz [[id(16)]];
	device R_STORE_T * Ryz [[id(17)]];
	device SIGMA_STORE_T * Sigma_x_xx [[id(18)]];
	device SIGMA_STORE_T * Sigma_y_xx [[id(19)]];
	device SIGMA_STORE_T * Sigma_z_xx [[id(20)]];
	device SIGMA_STORE_T * Sigma_x_yy [[id(21)]];
	device SIGMA_STORE_T * Sigma_y_yy [[id(22)]];
	device SIGMA_STORE_T * Sigma_z_yy [[id(23)]];
	device SIGMA_STORE_T * Sigma_x_zz [[id(24)]];
	device SIGMA_STORE_T * Sigma_y_zz [[id(25)]];
	device SIGMA_STORE_T * Sigma_z_zz [[id(26)]];
	device SIGMA_STORE_T * Sigma_x_xy [[id(27)]];
	device SIGMA_STORE_T * Sigma_y_xy [[id(28)]];
	device SIGMA_STORE_T * Sigma_x_xz [[id(29)]];
	device SIGMA_STORE_T * Sigma_z_xz [[id(30)]];
	device SIGMA_STORE_T * Sigma_y_yz [[id(31)]];
	device SIGMA_STORE_T * Sigma_z_yz [[id(32)]];
	device SIGMA_STORE_T * Sigma_xy [[id(33)]];
	device SIGMA_STORE_T * Sigma_xz [[id(34)]];
	device SIGMA_STORE_T * Sigma_yz [[id(35)]];
	device SIGMA_STORE_T * Sigma_xx [[id(36)]];
	device SIGMA_STORE_T * Sigma_yy [[id(37)]];
	device SIGMA_STORE_T * Sigma_zz [[id(38)]];
	device mexType * Pressure [[id(39)]];
	device mexType * SqrAcc [[id(40)]];
};

struct FDTD_ArgsOut { // write only
	device mexType * SensorOutput [[id(0)]];
};

#define k_LambdaMiuMatOverH_pr (ArgsIn.LambdaMiuMatOverH)
#define k_LambdaMatOverH_pr (ArgsIn.LambdaMatOverH)
#define k_MiuMatOverH_pr (ArgsIn.MiuMatOverH)
#define k_TauLong_pr (ArgsIn.TauLong)
#define k_OneOverTauSigma_pr (ArgsIn.OneOverTauSigma)
#define k_TauShear_pr (ArgsIn.TauShear)
#define k_InvRhoMatH_pr (ArgsIn.InvRhoMatH)
#define k_Ox_pr (ArgsIn.Ox)
#define k_Oy_pr (ArgsIn.Oy)
#define k_Oz_pr (ArgsIn.Oz)
#define k_SourceFunctions_pr (ArgsIn.SourceFunctions)
#define k_IndexSensorMap_pr (ArgsIn.IndexSensorMap)
#define k_SourceMap_pr (ArgsIn.SourceMap)
#define k_MaterialMap_pr (ArgsIn.MaterialMap)
#define k_ReflectorMask_pr (ArgsIn.ReflectorMask)
#define k_V_x_x_pr V_ACCESS(ArgsInOut.V_x_x)
#define k_V_y_x_pr V_ACCESS(ArgsInOut.V_y_x)
#define k_V_z_x_pr V_ACCESS(ArgsInOut.V_z_x)
#define k_V_x_y_pr V_ACCESS(ArgsInOut.V_x_y)
#define k_V_y_y_pr V_ACCESS(ArgsInOut.V_y_y)
#define k_V_z_y_pr V_ACCESS(ArgsInOut.V_z_y)
#define k_V_x_z_pr V_ACCESS(ArgsInOut.V_x_z)
#define k_V_y_z_pr V_ACCESS(ArgsInOut.V_y_z)
#define k_V_z_z_pr V_ACCESS(ArgsInOut.V_z_z)
#define k_Vx_pr V_ACCESS(ArgsInOut.Vx)
#define k_Vy_pr V_ACCESS(ArgsInOut.Vy)
#define k_Vz_pr V_ACCESS(ArgsInOut.Vz)
#define k_Rxx_pr R_ACCESS(ArgsInOut.Rxx)
#define k_Ryy_pr R_ACCESS(ArgsInOut.Ryy)
#define k_Rzz_pr R_ACCESS(ArgsInOut.Rzz)
#define k_Rxy_pr R_ACCESS(ArgsInOut.Rxy)
#define k_Rxz_pr R_ACCESS(ArgsInOut.Rxz)
#define k_Ryz_pr R_ACCESS(ArgsInOut.Ryz)
#define k_Sigma_x_xx_pr SIGMA_ACCESS(ArgsInOut.Sigma_x_xx)
#define k_Sigma_y_xx_pr SIGMA_ACCESS(ArgsInOut.Sigma_y_xx)
#define k_Sigma_z_xx_pr SIGMA_ACCESS(ArgsInOut.Sigma_z_xx)
#define k_Sigma_x_yy_pr SIGMA_ACCESS(ArgsInOut.Sigma_x_yy)
#define k_Sigma_y_yy_pr SIGMA_ACCESS(ArgsInOut.Sigma_y_yy)
#define k_Sigma_z_yy_pr SIGMA_ACCESS(ArgsInOut.Sigma_z_yy)
#define k_Sigma_x_zz_pr SIGMA_ACCESS(ArgsInOut.Sigma_x_zz)
#define k_Sigma_y_zz_pr SIGMA_ACCESS(ArgsInOut.Sigma_y_zz)
#define k_Sigma_z_zz_pr SIGMA_ACCESS(ArgsInOut.Sigma_z_zz)
#define k_Sigma_x_xy_pr SIGMA_ACCESS(ArgsInOut.Sigma_x_xy)
#define k_Sigma_y_xy_pr SIGMA_ACCESS(ArgsInOut.Sigma_y_xy)
#define k_Sigma_x_xz_pr SIGMA_ACCESS(ArgsInOut.Sigma_x_xz)
#define k_Sigma_z_xz_pr SIGMA_ACCESS(ArgsInOut.Sigma_z_xz)
#define k_Sigma_y_yz_pr SIGMA_ACCESS(ArgsInOut.Sigma_y_yz)
#define k_Sigma_z_yz_pr SIGMA_ACCESS(ArgsInOut.Sigma_z_yz)
#define k_Sigma_xy_pr SIGMA_ACCESS(ArgsInOut.Sigma_xy)
#define k_Sigma_xz_pr SIGMA_ACCESS(ArgsInOut.Sigma_xz)
#define k_Sigma_yz_pr SIGMA_ACCESS(ArgsInOut.Sigma_yz)
#define k_Sigma_xx_pr SIGMA_ACCESS(ArgsInOut.Sigma_xx)
#define k_Sigma_yy_pr SIGMA_ACCESS(ArgsInOut.Sigma_yy)
#define k_Sigma_zz_pr SIGMA_ACCESS(ArgsInOut.Sigma_zz)
#define k_Pressure_pr (ArgsInOut.Pressure)
#define k_SqrAcc_pr (ArgsInOut.SqrAcc)
#define k_SensorOutput_pr (ArgsOut.SensorOutput)
#elif defined(MLX)
// MLX binds every kernel input as its own buffer (no argument buffers, at most 31 per kernel). The host
// (StaggeredFDTD_3D_With_Relaxation_MLX.py) binds each large array directly and packs the small and PML
// arrays into a few buffers. It writes the k_<Name>_pr pointer of every array in the kernel header, with
// the offsets inside the packed buffers as compile-time constants, so no offset table is read at run time.
#else
// Arrays packed in shared buffers, with their offsets read from p_INDEX_MEX/p_INDEX_UINT
#define __def_MEX_VAR_0(__NameVar)  (&p_MEX_BUFFER_0[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_1(__NameVar)  (&p_MEX_BUFFER_1[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_2(__NameVar)  (&p_MEX_BUFFER_2[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_3(__NameVar)  (&p_MEX_BUFFER_3[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_4(__NameVar)  (&p_MEX_BUFFER_4[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_5(__NameVar)  (&p_MEX_BUFFER_5[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_6(__NameVar)  (&p_MEX_BUFFER_6[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_7(__NameVar)  (&p_MEX_BUFFER_7[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_8(__NameVar)  (&p_MEX_BUFFER_8[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_9(__NameVar)  (&p_MEX_BUFFER_9[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_10(__NameVar)  (&p_MEX_BUFFER_10[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 
#define __def_MEX_VAR_11(__NameVar)  (&p_MEX_BUFFER_11[ ((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar *2])) | (((unsigned long) (p_INDEX_MEX[CInd_ ##__NameVar*2+1]))<<32) ]) 

#define __def_UINT_VAR(__NameVar)  (&p_UINT_BUFFER[ ((unsigned long) (p_INDEX_UINT[CInd_ ##__NameVar*2])) | (((unsigned long) (p_INDEX_UINT[CInd_ ##__NameVar*2+1]))<<32) ])

#define k_V_x_x_pr  __def_MEX_VAR_0(V_x_x)
#define k_V_y_x_pr  __def_MEX_VAR_0(V_y_x)
#define k_V_z_x_pr  __def_MEX_VAR_0(V_z_x)
#define k_V_x_y_pr  __def_MEX_VAR_0(V_x_y)
#define k_V_y_y_pr  __def_MEX_VAR_0(V_y_y)
#define k_V_z_y_pr  __def_MEX_VAR_0(V_z_y)
#define k_V_x_z_pr  __def_MEX_VAR_0(V_x_z)
#define k_V_y_z_pr  __def_MEX_VAR_0(V_y_z)
#define k_V_z_z_pr  __def_MEX_VAR_0(V_z_z)

#define k_Vx_pr  __def_MEX_VAR_1(Vx)
#define k_Vy_pr  __def_MEX_VAR_1(Vy)
#define k_Vz_pr  __def_MEX_VAR_1(Vz)

#define k_Rxx_pr  __def_MEX_VAR_2(Rxx)
#define k_Ryy_pr  __def_MEX_VAR_2(Ryy)
#define k_Rzz_pr  __def_MEX_VAR_2(Rzz)

#define k_Rxy_pr  __def_MEX_VAR_3(Rxy)
#define k_Rxz_pr  __def_MEX_VAR_3(Rxz)
#define k_Ryz_pr  __def_MEX_VAR_3(Ryz)

#define k_Sigma_x_xx_pr  __def_MEX_VAR_4(Sigma_x_xx)
#define k_Sigma_y_xx_pr  __def_MEX_VAR_4(Sigma_y_xx)
#define k_Sigma_z_xx_pr  __def_MEX_VAR_4(Sigma_z_xx)
#define k_Sigma_x_yy_pr  __def_MEX_VAR_4(Sigma_x_yy)
#define k_Sigma_y_yy_pr  __def_MEX_VAR_4(Sigma_y_yy)
#define k_Sigma_z_yy_pr  __def_MEX_VAR_4(Sigma_z_yy)
#define k_Sigma_x_zz_pr  __def_MEX_VAR_4(Sigma_x_zz)
#define k_Sigma_y_zz_pr  __def_MEX_VAR_4(Sigma_y_zz)

#define k_Sigma_z_zz_pr  __def_MEX_VAR_5(Sigma_z_zz)
#define k_Sigma_x_xy_pr  __def_MEX_VAR_5(Sigma_x_xy)
#define k_Sigma_y_xy_pr  __def_MEX_VAR_5(Sigma_y_xy)
#define k_Sigma_x_xz_pr  __def_MEX_VAR_5(Sigma_x_xz)
#define k_Sigma_z_xz_pr  __def_MEX_VAR_5(Sigma_z_xz)
#define k_Sigma_y_yz_pr  __def_MEX_VAR_5(Sigma_y_yz)
#define k_Sigma_z_yz_pr  __def_MEX_VAR_5(Sigma_z_yz)

#define k_Sigma_xy_pr  __def_MEX_VAR_6(Sigma_xy)
#define k_Sigma_xz_pr  __def_MEX_VAR_6(Sigma_xz)
#define k_Sigma_yz_pr  __def_MEX_VAR_6(Sigma_yz)

#define k_Sigma_xx_pr  __def_MEX_VAR_7(Sigma_xx)
#define k_Sigma_yy_pr  __def_MEX_VAR_7(Sigma_yy)
#define k_Sigma_zz_pr  __def_MEX_VAR_7(Sigma_zz)

#define k_SourceFunctions_pr __def_MEX_VAR_8(SourceFunctions)

#define k_LambdaMiuMatOverH_pr  __def_MEX_VAR_9(LambdaMiuMatOverH)
#define k_LambdaMatOverH_pr     __def_MEX_VAR_9(LambdaMatOverH)
#define k_MiuMatOverH_pr        __def_MEX_VAR_9(MiuMatOverH)
#define k_TauLong_pr            __def_MEX_VAR_9(TauLong)
#define k_OneOverTauSigma_pr    __def_MEX_VAR_9(OneOverTauSigma)
#define k_TauShear_pr           __def_MEX_VAR_9(TauShear)
#define k_InvRhoMatH_pr         __def_MEX_VAR_9(InvRhoMatH)
#define k_Ox_pr  __def_MEX_VAR_9(Ox)
#define k_Oy_pr  __def_MEX_VAR_9(Oy)
#define k_Oz_pr  __def_MEX_VAR_9(Oz)
#define k_Pressure_pr  __def_MEX_VAR_9(Pressure)

#define k_SqrAcc_pr  __def_MEX_VAR_10(SqrAcc)

#define k_SensorOutput_pr  __def_MEX_VAR_11(SensorOutput)

#define k_IndexSensorMap_pr  __def_UINT_VAR(IndexSensorMap)
#define k_SourceMap_pr		 __def_UINT_VAR(SourceMap)
#define k_MaterialMap_pr	 __def_UINT_VAR(MaterialMap)
#define k_ReflectorMask_pr	 __def_UINT_VAR(ReflectorMask)
#endif
