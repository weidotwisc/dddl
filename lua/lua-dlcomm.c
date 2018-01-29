/*
 * lua-dlcomm.c: lua binding for DLCOMM
 *
 * Primary contact:
 *     weiz@us.ibm.com
 */

#if defined (__cplusplus)
extern "C" {
#endif

#include <string.h>
#include <lua.h>
#include <lauxlib.h>
#include <lualib.h>
/* torch/install/include/TH/generic */
#include <TH/TH.h>
/* torch/install/include */
#include <luaT.h>
/* #include <TH/generic/THStorage.h> */

#if defined (__cplusplus)
}
#endif

#include "dlcommC.h"

typedef struct {
	void  *data;
	long   size;
	int    refcount;
	char   flag;
} ldlcomm_THStorage;

static int ldlcomm_init(lua_State *L)
{

	init();
	return 0;
}

static int ldlcomm_init_mt(lua_State *L)
{

	init_mt();
	return 0;
}


/* THStorage: torch/pkg/torch/lib/TH/generic/THStorage.h */
static int ldlcomm_allreduce(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	int sz =  luaL_checkint(L, 2);
	allreduce((float*) t->data, sz);
	
	return 0;
}

static int ldlcomm_bcast(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	int sz =  luaL_checkint(L, 2);
	bcast((float*) t->data, sz);

	return 0;
}


static int ldlcomm_finalize(lua_State *L){
  finalize();
  return 0;
}

static int ldlcomm_get_rank(lua_State *L){
	int res = getRank();
	lua_pushinteger(L, res); // push integer on the stack
	return 1; // 1 means the number of returns is 1
}

static int ldlcomm_get_world_size(lua_State *L){
	int res = getWorldSize();
	lua_pushinteger(L, res); // push integer on the stack
	return 1; // 1 means the number of returns is 1
}

static int ldlcomm_syncp2p_init(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	
	int cnt =  luaL_checkint(L, 1);
	syncp2p_init(cnt);
	
	return 0;
}

static int ldlcomm_syncp2p_push_pull_weights(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	syncp2p_push_pull_weights((float*)t->data);
	return 0;
}

static int ldlcomm_syncp2padv_init(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	
	int cnt =  luaL_checkint(L, 1);
	syncp2padv_init(cnt);
	
	return 0;
}

static int ldlcomm_syncp2padv_push_weights(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	syncp2padv_push_weights((float*)t->data);
	return 0;
}

static int ldlcomm_syncp2padv_pull_weights(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	syncp2padv_pull_weights((float*)t->data);
	return 0;
}

static int ldlcomm_asyncp2p_init(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	
	int cnt =  luaL_checkint(L, 1);
	asyncp2p_init(cnt);
	
	return 0;
}

static int ldlcomm_asyncp2p_init_wbuf(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	asyncp2p_init_wbuf((float*)t->data);
	return 0;
}


static int ldlcomm_asyncp2p_push_weights(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	asyncp2p_push_weights((float*)t->data);
	return 0;
}

static int ldlcomm_asyncp2p_pull_weights(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	asyncp2p_pull_weights((float*)t->data);
	return 0;
}

static int ldlcomm_asyncp2p_get_epoch(lua_State *L){
	int res = asyncp2p_get_epoch();
	lua_pushinteger(L, res); // push integer on the stack
	return 1; // 1 means the number of returns is 1
}

static int ldlcomm_asyncp2p_set_minibatch_per_epoch(lua_State *L)
{

	int         mbpe;

	/* Check the arguments are valid. */

	mbpe =  luaL_checkint(L, 1);

	asyncp2p_set_minibatch_per_epoch(mbpe);


	return 0;
}

static int ldlcomm_asyncp2p_set_total_epochs(lua_State *L)
{

	int         e;

	/* Check the arguments are valid. */

	e =  luaL_checkint(L, 1);

	asyncp2p_set_total_epochs(e);


	return 0;
}

static int ldlcomm_asyncp2padv_init(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;


	int cnt =  luaL_checkint(L, 1);
	int extraLines =  luaL_checkint(L, 2); // added on 2017-10-24

	asyncp2padv_init(cnt, extraLines);

	return 0;
}

static int ldlcomm_asyncp2padv_init_wbuf(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	asyncp2padv_init_wbuf((float*)t->data);
	return 0;
}


static int ldlcomm_asyncp2padv_push_gradients(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	asyncp2padv_push_gradients((float*)t->data);
	return 0;
}

static int ldlcomm_asyncp2padv_pull_weights(lua_State *L)
{

	ldlcomm_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);
	asyncp2padv_pull_weights((float*)t->data);
	return 0;
}

static int ldlcomm_asyncp2padv_get_epoch(lua_State *L){
	int res = asyncp2padv_get_epoch();
	lua_pushinteger(L, res); // push integer on the stack
	return 1; // 1 means the number of returns is 1
}


static float luaL_checkfloat(lua_State *L, int args){
	float res = lua_tonumber(L, -1);
	return res;
}

static int ldlcomm_asyncp2padv_set_minibatch_per_epoch(lua_State *L)
{

	int         mbpe;

	/* Check the arguments are valid. */

	mbpe =  luaL_checkint(L, 1);

	asyncp2padv_set_minibatch_per_epoch(mbpe);


	return 0;
}

static int ldlcomm_asyncp2padv_set_total_epochs(lua_State *L)
{

	int         e;

	/* Check the arguments are valid. */

	e =  luaL_checkint(L, 1);

	asyncp2padv_set_total_epochs(e);


	return 0;
}





static int ldlcomm_optim_sgd_set_lr(lua_State *L)
{

	float         lr;

	/* Check the arguments are valid. */

	lr =  luaL_checkfloat(L, 1);

	optim_sgd_set_lr(lr);


	return 0;
}

static int ldlcomm_optim_sgd_set_lrd(lua_State *L)
{

	float         lrd;

	/* Check the arguments are valid. */

	lrd =  luaL_checkfloat(L, 1);

	optim_sgd_set_lrd(lrd);


	return 0;
}

static int ldlcomm_optim_sgd_set_wd(lua_State *L)
{

	float         wd;

	/* Check the arguments are valid. */

	wd =  luaL_checkfloat(L, 1);

	optim_sgd_set_wd(wd);


	return 0;
}

static int ldlcomm_optim_sgd_set_mom(lua_State *L)
{

	float         mom;

	/* Check the arguments are valid. */

	mom =  luaL_checkfloat(L, 1);

	optim_sgd_set_mom(mom);


	return 0;
}

static int ldlcomm_optim_sgd_set_damp(lua_State *L)
{

	float         damp;

	/* Check the arguments are valid. */

	damp =  luaL_checkfloat(L, 1);

	optim_sgd_set_damp(damp);

	return 0;
}

static int ldlcomm_optim_sgd_set_nesterov(lua_State *L)
{



	/* Check the arguments are valid. */

	int _nesterovInt =  luaL_checkint(L, 1);

	optim_sgd_set_nesterov(_nesterovInt);

	return 0;
}

static int ldlcomm_optim_sgd_init(lua_State *L)
{



	/* Check the arguments are valid. */

	int elemCnt =  luaL_checkint(L, 1);

	optim_sgd_init(elemCnt);

	return 0;
}

static int ldlcomm_optim_sgd_print(lua_State *L)
{
	optim_sgd_print();
	return 0;
}


static int ldlcomm_optim_sgd(lua_State *L)
{
  ldlcomm_THStorage  *w;
  ldlcomm_THStorage  *dfdx;
  const char *type;

	type = luaT_typename(L, 1);
	w = luaT_toudata(L, 1, type);
	type = luaT_typename(L, 2);
	dfdx = luaT_toudata(L, 2, type);
	optim_sgd((float*)w->data, (float*)dfdx->data);
	return 0;



}



static const struct luaL_Reg ldlcomm_functions[] = {
	{ "init",          ldlcomm_init   },
	{ "init_mt",          ldlcomm_init_mt   },
	{ "get_rank",          ldlcomm_get_rank   },
	{"get_world_size", ldlcomm_get_world_size},
	{"bcast", ldlcomm_bcast},
	{ "allreduce",		   ldlcomm_allreduce},
	{ "finalize", ldlcomm_finalize},
	{"syncp2p_init", ldlcomm_syncp2p_init},
	{"syncp2p_push_pull_weights", ldlcomm_syncp2p_push_pull_weights},
	{"syncp2padv_init", ldlcomm_syncp2padv_init},
	{"syncp2padv_push_weights", ldlcomm_syncp2padv_push_weights},
	{"syncp2padv_pull_weights", ldlcomm_syncp2padv_pull_weights},
	{"asyncp2p_init", ldlcomm_asyncp2p_init},
	{"asyncp2p_init_wbuf", ldlcomm_asyncp2p_init_wbuf},
	{"asyncp2p_push_weights", ldlcomm_asyncp2p_push_weights},
	{"asyncp2p_pull_weights", ldlcomm_asyncp2p_pull_weights},
	{"asyncp2p_get_epoch", ldlcomm_asyncp2p_get_epoch},
	{"asyncp2p_set_minibatch_per_epoch", ldlcomm_asyncp2p_set_minibatch_per_epoch},
	{"asyncp2p_set_total_epochs",  ldlcomm_asyncp2p_set_total_epochs},
	{"asyncp2padv_init", ldlcomm_asyncp2padv_init},
	{"asyncp2padv_init_wbuf", ldlcomm_asyncp2padv_init_wbuf},
	{"asyncp2padv_push_gradients", ldlcomm_asyncp2padv_push_gradients},
	{"asyncp2padv_pull_weights", ldlcomm_asyncp2padv_pull_weights},
	{"asyncp2padv_get_epoch", ldlcomm_asyncp2padv_get_epoch},
	{"asyncp2padv_set_minibatch_per_epoch", ldlcomm_asyncp2padv_set_minibatch_per_epoch},
	{"asyncp2padv_set_total_epochs",  ldlcomm_asyncp2padv_set_total_epochs},
	{"optim_sgd_set_lr", ldlcomm_optim_sgd_set_lr},
	{"optim_sgd_set_lrd", ldlcomm_optim_sgd_set_lrd},
	{"optim_sgd_set_wd", ldlcomm_optim_sgd_set_wd},
	{"optim_sgd_set_mom", ldlcomm_optim_sgd_set_mom},
	{"optim_sgd_set_damp", ldlcomm_optim_sgd_set_damp},
	{"optim_sgd_set_nesterov", ldlcomm_optim_sgd_set_nesterov},
	{"optim_sgd_init", ldlcomm_optim_sgd_init},
	{"optim_sgd_print", ldlcomm_optim_sgd_print},
	{"optim_sgd", ldlcomm_optim_sgd},
	{ NULL,            NULL                 },
};
 
int luaopen_libldlcomm(lua_State *L)
{
	/* Create the metatable and put it on the stack. */
	luaL_newmetatable(L, "LAr");
	/* Duplicate the metatable on the stack (We know have 2). */
        lua_pushvalue(L, -1);

	/* Pop the first metatable off the stack and assign it to __index
	 * of the second one. We set the metatable for the table to itself.
	 * This is equivalent to the following in lua:
	 * metatable = {}
	 * metatable.__index = metatable
	lua_setfield(L, -2, "__index");
	 */
 
#if LUA_VERSION_NUM == 501
	/* LUA 5.1, LUAJIT 2.0, LUAJIT 2.1 */
	/* setup obejct methods */
	luaL_register(L, NULL, ldlcomm_functions);
#else
	/* Set the methods to the metatable that should be accessed via
	 * object:func
	 */
	luaL_setfuncs(L, ldlcomm_functions, 0);
 
	/* for compile warning luaL_typerror */
	if (false)
		luaL_typerror(L, 0, "holding");
#endif

	return 1;
}

