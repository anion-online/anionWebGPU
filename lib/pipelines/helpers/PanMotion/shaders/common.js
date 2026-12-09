
//#region src/pipelines/helpers/PanMotion/shaders/common.wgsl
var common_default = "const MAX_CANDIDATES=121u;struct Pan{d:vec2f,gate:u32,primed:u32,v:vec2f,dpx:vec2f,best:vec2i,cam:atomic<u32>,pad:u32,costs:array<f32,MAX_CANDIDATES>,}struct Params{span:f32,cap:f32,tau:f32,camMin:f32,dMin:f32,dMax:f32,steady:f32,area:f32,size:vec2f,}struct Level{radius:i32,level:u32,groups:u32,area:u32,stride:u32,top:u32,a:u32,b:u32,}";
//#endregion
export { common_default as default };
